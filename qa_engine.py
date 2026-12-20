"""Core Retrieval-Augmented Generation (RAG) & Study Assistant engine for PDF Q&A."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, BinaryIO

import numpy as np
import pandas as pd
import requests
from pypdf import PdfReader
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import ollama
except ImportError:  # pragma: no cover
    ollama = None


STOP_WORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "between", "by", "can",
    "could", "define", "describe", "did", "do", "does", "explain", "for", "from",
    "give", "how", "in", "into", "is", "it", "its", "list", "me", "more", "of",
    "on", "or", "please", "tell", "that", "the", "their", "them", "these", "this",
    "those", "to", "us", "was", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "would", "you", "your",
}

SUMMARY_TRIGGERS = (
    "summarize", "summary", "overview", "what is this pdf", "what is this document",
    "about this pdf", "about this document", "main topic", "main topics",
    "key points", "highlights", "topics covered", "table of contents", "outline",
)


@dataclass
class DocumentChunk:
    """Represents an indexed text chunk extracted from a specific PDF page."""

    chunk_id: str
    source_name: str
    page_number: int
    text: str
    word_count: int
    char_count: int


@dataclass
class RetrievalResult:
    """Represents a retrieved chunk along with its relevance score."""

    chunk: DocumentChunk
    score: float


def _clean_text(text: str) -> str:
    """Normalize whitespace and strip non-printable characters from extracted text."""
    return re.sub(r"\s+", " ", text or "").strip()


def _tokenize(text: str) -> list[str]:
    """Return lowercase alphanumeric tokens excluding common stop words."""
    tokens = re.findall(r"[a-zA-Z0-9\*\+\-]+", text.lower())
    return [tok for tok in tokens if tok not in STOP_WORDS and len(tok) > 1]


def _stem_token(tok: str) -> str:
    """Lightweight suffix stemmer so singular/plural and verb forms match reliably."""
    for suffix in ("ization", "ation", "ments", "ment", "ing", "ies", "ied", "ers", "ed", "es", "s"):
        if len(tok) > len(suffix) + 3 and tok.endswith(suffix):
            if suffix in ("ies", "ied"):
                return tok[: -len(suffix)] + "y"
            return tok[: -len(suffix)]
    return tok


def _stem_set(text: str) -> set[str]:
    """Return set of lightweight-stemmed content tokens."""
    return {_stem_token(t) for t in _tokenize(text)}


def _split_sentences(text: str) -> list[str]:
    """Split a paragraph into clean prose sentences, skipping metadata labels."""
    cleaned = re.sub(r"Key Terms:\s*[^.]+\.", "", text)
    cleaned = re.sub(r"Chapter \d+:\s*[^\n.]+", "", cleaned)
    parts = re.split(r"(?<=[.!?])\s+", cleaned.strip())
    return [
        p.strip()
        for p in parts
        if len(p.strip().split()) >= 6
        and (p.strip()[0].isupper() or p.strip()[0].isdigit())
        and not p.strip().endswith((").", "(Beginner).", "(Intermediate).", "(Advanced)."))
    ]


def extract_text_from_pdf(pdf_source: str | BinaryIO) -> list[tuple[int, str]]:
    """Extract cleaned text per 1-indexed page from a PDF file path or stream."""
    reader = PdfReader(pdf_source)
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = _clean_text(raw_text)
        if cleaned:
            pages.append((idx, cleaned))
    return pages


def chunk_pages(
    pages: list[tuple[int, str]],
    source_name: str,
    chunk_size: int = 120,
    overlap: int = 30,
) -> list[DocumentChunk]:
    """Split extracted PDF pages into overlapping word chunks while preserving page citations."""
    chunks: list[DocumentChunk] = []
    step = max(20, chunk_size - overlap)

    for page_num, text in pages:
        words = text.split()
        if not words:
            continue
        if len(words) <= chunk_size:
            chunk_text = " ".join(words)
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source_name}_p{page_num}_c1",
                    source_name=source_name,
                    page_number=page_num,
                    text=chunk_text,
                    word_count=len(words),
                    char_count=len(chunk_text),
                )
            )
            continue

        chunk_idx = 1
        for start in range(0, len(words), step):
            window = words[start : start + chunk_size]
            if not window:
                break
            chunk_text = " ".join(window)
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source_name}_p{page_num}_c{chunk_idx}",
                    source_name=source_name,
                    page_number=page_num,
                    text=chunk_text,
                    word_count=len(window),
                    char_count=len(chunk_text),
                )
            )
            chunk_idx += 1
            if start + chunk_size >= len(words):
                break
    return chunks


class LocalRAGIndex:
    """Hybrid word + character-ngram TF-IDF + stemmed keyword retriever."""

    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self.word_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
        )
        if chunks:
            texts = [c.text for c in chunks]
            self.word_matrix = self.word_vectorizer.fit_transform(texts)
            self.char_matrix = self.char_vectorizer.fit_transform(texts)
            self.matrix = hstack([self.word_matrix * 0.75, self.char_matrix * 0.25]).tocsr()
        else:
            self.word_matrix = None
            self.char_matrix = None
            self.matrix = None

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievalResult]:
        """Return the top-k most relevant document chunks for a natural-language query."""
        if not self.chunks or self.matrix is None or not query.strip():
            return []

        # Handle explicit page-number requests like "what is on page 3?"
        page_match = re.search(r"\bpage\s+(\d+)\b", query.lower())
        if page_match:
            target_page = int(page_match.group(1))
            page_chunks = [c for c in self.chunks if c.page_number == target_page]
            if page_chunks:
                return [
                    RetrievalResult(chunk=c, score=0.95)
                    for c in page_chunks[:top_k]
                ]

        # Handle whole-document summary / overview requests
        q_lower = query.lower().strip()
        if any(trigger in q_lower for trigger in SUMMARY_TRIGGERS):
            seen_pages: set[int] = set()
            overview_results: list[RetrievalResult] = []
            for ch in self.chunks:
                if ch.page_number not in seen_pages:
                    seen_pages.add(ch.page_number)
                    overview_results.append(RetrievalResult(chunk=ch, score=0.9))
            return overview_results[: max(top_k, 6)]

        q_word = self.word_vectorizer.transform([query])
        q_char = self.char_vectorizer.transform([query])
        word_scores = cosine_similarity(q_word, self.word_matrix).flatten()
        char_scores = cosine_similarity(q_char, self.char_matrix).flatten()
        tfidf_scores = 0.75 * word_scores + 0.25 * char_scores

        q_stems = _stem_set(query)
        combined_scores = np.zeros(len(self.chunks), dtype=float)
        for idx, chunk in enumerate(self.chunks):
            c_stems = _stem_set(chunk.text)
            overlap = len(q_stems & c_stems) / max(1, len(q_stems))
            if word_scores[idx] < 0.02 and overlap == 0:
                continue
            combined_scores[idx] = 0.72 * float(tfidf_scores[idx]) + 0.28 * overlap

        top_indices = np.argsort(combined_scores)[::-1][:top_k]
        return [
            RetrievalResult(chunk=self.chunks[i], score=round(float(combined_scores[i]), 4))
            for i in top_indices
            if combined_scores[i] > 0.08
        ]


def _build_document_summary(results: list[RetrievalResult]) -> dict[str, Any]:
    """Synthesize a clean page-by-page overview answer for summary/topic questions."""
    bullets: list[str] = []
    seen_sents: set[str] = set()
    citations: list[tuple[str, int]] = []
    for res in results:
        sents = _split_sentences(res.chunk.text)
        chosen = next((s for s in sents if s.lower() not in seen_sents), None)
        if not chosen and not sents:
            chosen = res.chunk.text[:220].strip()
        if chosen:
            seen_sents.add(chosen.lower())
            bullets.append(f"**Page {res.chunk.page_number}:** {chosen}")
        citations.append((res.chunk.source_name, res.chunk.page_number))

    unique_pages = sorted({pg for _, pg in citations})
    if len(unique_pages) == 1:
        lead = f"Here is a summary of **Page {unique_pages[0]}** in your PDF:"
    else:
        lead = f"Here is a concise overview across **{len(unique_pages)} pages** of your PDF:"
    return {
        "answer": lead,
        "key_points": bullets,
        "citations": sorted(set(citations)),
        "confidence": 92.0,
        "engine": "Smart Local RAG (Document Overview)",
    }


def synthesize_local_answer(query: str, results: list[RetrievalResult], all_chunks: list[DocumentChunk] | None = None) -> dict[str, Any]:
    """Synthesize a clear, grounded, citation-backed answer from retrieved PDF chunks."""
    if not results:
        topic_hints = ""
        if all_chunks:
            sample_pages = sorted({c.page_number for c in all_chunks})
            topic_hints = f" The loaded PDF has content on pages {sample_pages[0]}–{sample_pages[-1]}."
        return {
            "answer": (
                "I could not find a strong match for that question in the loaded PDF."
                + topic_hints
                + " Try using keywords from the document, or ask **'Summarize this PDF'** to see all covered topics."
            ),
            "key_points": [],
            "citations": [],
            "confidence": 0.0,
            "engine": "Smart Local RAG (Offline)",
        }

    q_lower = query.lower().strip()
    if any(trigger in q_lower for trigger in SUMMARY_TRIGGERS) or re.search(r"\bpage\s+\d+\b", q_lower):
        return _build_document_summary(results)

    q_stems = _stem_set(query)
    scored_sentences: list[tuple[float, int, str, str]] = []
    seen_sentences: set[str] = set()

    for rank, res in enumerate(results):
        rank_weight = 1.0 / (1.0 + 0.2 * rank)
        for sent in _split_sentences(res.chunk.text):
            norm = sent.lower()
            if norm in seen_sentences:
                continue
            seen_sentences.add(norm)
            s_stems = _stem_set(sent)
            overlap = len(q_stems & s_stems) / max(1, len(q_stems))
            sent_score = (0.68 * overlap + 0.32 * res.score) * rank_weight
            scored_sentences.append((sent_score, res.chunk.page_number, res.chunk.source_name, sent))

    scored_sentences.sort(key=lambda item: item[0], reverse=True)
    top_sentences = scored_sentences[:5]

    if not top_sentences:
        lead = results[0].chunk
        return {
            "answer": lead.text,
            "key_points": [],
            "citations": sorted({(r.chunk.source_name, r.chunk.page_number) for r in results}),
            "confidence": round(min(98.0, max(35.0, results[0].score * 145)), 1),
            "engine": "Smart Local RAG (Offline)",
        }

    direct_answer = " ".join(item[3] for item in top_sentences[:2])
    key_points = [f"{item[3]} *(Page {item[1]})*" for item in top_sentences[2:5]]
    citations = sorted({(r.chunk.source_name, r.chunk.page_number) for r in results})
    confidence = round(min(98.5, max(35.0, results[0].score * 155)), 1)

    return {
        "answer": direct_answer,
        "key_points": key_points,
        "citations": citations,
        "confidence": confidence,
        "engine": "Smart Local RAG (Offline)",
    }


def get_ollama_models() -> list[str]:
    """Return locally available Ollama model names if the Ollama service is reachable."""
    if ollama is None:
        return []
    try:
        listing = ollama.list()
        models = listing.get("models", []) if isinstance(listing, dict) else getattr(listing, "models", [])
        names = []
        for m in models:
            name = m.get("model") if isinstance(m, dict) else getattr(m, "model", None)
            if name:
                names.append(name)
        return names
    except Exception:
        return []


def _build_grounded_prompt(query: str, results: list[RetrievalResult]) -> str:
    """Create a strict grounded RAG prompt with page citations."""
    context_blocks = [
        f"[{r.chunk.source_name} - Page {r.chunk.page_number}]\n{r.chunk.text}"
        for r in results
    ]
    context_str = "\n\n".join(context_blocks)
    return (
        "You are a helpful AI Study Assistant. Answer the user's question clearly and directly using ONLY "
        "the PDF excerpts below. Use short bullet points if helpful and cite page numbers like [Page X]. "
        "If the excerpts do not contain the answer, say so clearly.\n\n"
        f"PDF EXCERPTS:\n{context_str}\n\n"
        f"QUESTION: {query}\n\n"
        "CLEAR ANSWER:"
    )


def generate_answer(
    query: str,
    results: list[RetrievalResult],
    mode: str = "Smart Local RAG (Offline)",
    ollama_model: str = "llama3.2",
    cloud_provider: str = "Gemini",
    api_key: str = "",
    all_chunks: list[DocumentChunk] | None = None,
) -> dict[str, Any]:
    """Generate an answer using the chosen engine, falling back cleanly to Local RAG if unavailable."""
    local_out = synthesize_local_answer(query, results, all_chunks=all_chunks)
    if not results or mode == "Smart Local RAG (Offline)":
        return local_out

    prompt = _build_grounded_prompt(query, results)

    if mode == "Local LLM (Ollama)":
        if ollama is None:
            local_out["engine"] = "Smart Local RAG (ollama package unavailable)"
            return local_out
        try:
            response = ollama.chat(
                model=ollama_model.strip() or "llama3.2",
                messages=[{"role": "user", "content": prompt}],
            )
            content = response["message"]["content"].strip()
            if content:
                local_out["answer"] = content
                local_out["key_points"] = []
                local_out["engine"] = f"Local LLM via Ollama ({ollama_model})"
                return local_out
        except Exception as exc:
            local_out["engine"] = f"Smart Local RAG (Ollama offline: {exc})"
            return local_out

    if mode == "Cloud API (Gemini / OpenAI)":
        if not api_key.strip():
            local_out["engine"] = "Smart Local RAG (Enter API key for Cloud LLM)"
            return local_out
        try:
            if cloud_provider == "Gemini":
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"gemini-2.0-flash:generateContent?key={api_key.strip()}"
                )
                resp = requests.post(
                    url,
                    json={"contents": [{"parts": [{"text": prompt}]}]},
                    timeout=20,
                )
                resp.raise_for_status()
                text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            else:
                resp = requests.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key.strip()}"},
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.2,
                    },
                    timeout=20,
                )
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"].strip()

            if text:
                local_out["answer"] = text
                local_out["key_points"] = []
                local_out["engine"] = f"Cloud RAG ({cloud_provider})"
                return local_out
        except Exception as exc:
            local_out["engine"] = f"Smart Local RAG (Cloud fallback: {exc})"
            return local_out

    return local_out


def generate_study_materials(chunks: list[DocumentChunk], max_items: int = 6) -> dict[str, Any]:
    """Build executive summary points, active-recall flashcards, and MCQs from PDF chunks."""
    if not chunks:
        return {"summary": [], "flashcards": [], "quiz": []}

    step = max(1, len(chunks) // max_items)
    selected_chunks = chunks[::step][:max_items]

    summary_points: list[str] = []
    flashcards: list[dict[str, Any]] = []
    quiz: list[dict[str, Any]] = []

    all_sentences: list[tuple[int, str]] = []
    for ch in chunks:
        for s in _split_sentences(ch.text):
            if 8 <= len(s.split()) <= 36:
                all_sentences.append((ch.page_number, s))

    for idx, ch in enumerate(selected_chunks):
        sents = _split_sentences(ch.text)
        if not sents:
            continue
        lead_sent = sents[0]
        summary_points.append(f"**Page {ch.page_number}:** {lead_sent}")

        key_terms = [t for t in _tokenize(lead_sent) if len(t) > 3][:4]
        topic_hint = ", ".join(key_terms).title() if key_terms else f"Concept {idx + 1}"
        flashcards.append(
            {
                "id": idx + 1,
                "front": f"Explain the core concept related to: {topic_hint} (Page {ch.page_number})",
                "back": " ".join(sents[:2]),
                "page": ch.page_number,
            }
        )

        distractors = [
            s for pg, s in all_sentences if pg != ch.page_number and s != lead_sent
        ]
        if len(distractors) >= 3:
            options = [lead_sent, distractors[0], distractors[1], distractors[2]]
            shift = idx % 4
            rotated = options[shift:] + options[:shift]
            quiz.append(
                {
                    "id": idx + 1,
                    "question": f"Which statement accurately reflects content on Page {ch.page_number} regarding {topic_hint}?",
                    "options": rotated,
                    "correct": lead_sent,
                    "page": ch.page_number,
                }
            )

    return {
        "summary": summary_points,
        "flashcards": flashcards,
        "quiz": quiz,
    }


def _compute_token_f1(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 score between a predicted answer and a reference answer."""
    pred_tokens = _tokenize(prediction)
    gold_tokens = _tokenize(ground_truth)
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = set(pred_tokens) & set(gold_tokens)
    if not common:
        return 0.0
    precision = len(common) / len(set(pred_tokens))
    recall = len(common) / len(set(gold_tokens))
    return round(2 * precision * recall / (precision + recall), 4)


def evaluate_on_dataset(df: pd.DataFrame, index: LocalRAGIndex, top_k: int = 3) -> pd.DataFrame:
    """Evaluate the LocalRAGIndex across all rows of the benchmark study QA dataset."""
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        results = index.retrieve(str(row["question"]), top_k=top_k)
        answer_pack = synthesize_local_answer(str(row["question"]), results, all_chunks=index.chunks)
        retrieved_pages = [r.chunk.page_number for r in results]
        expected_page = int(row["page_number"])
        page_hit = expected_page in retrieved_pages
        top_score = results[0].score if results else 0.0
        token_f1 = _compute_token_f1(answer_pack["answer"], str(row["ground_truth_answer"]))
        records.append(
            {
                "id": row["id"],
                "category": row["category"],
                "difficulty": row["difficulty"],
                "expected_page": expected_page,
                "top_retrieved_page": retrieved_pages[0] if retrieved_pages else None,
                "page_hit_at_k": int(page_hit),
                "similarity_score": round(top_score, 4),
                "token_f1": token_f1,
            }
        )
    return pd.DataFrame(records)
