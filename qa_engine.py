"""Core Retrieval-Augmented Generation (RAG) & Study Assistant engine for PDF Q&A."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, BinaryIO

import numpy as np
import pandas as pd
import requests
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import ollama
except ImportError:  # pragma: no cover
    ollama = None


STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "in", "is", "it", "its", "of", "on", "or", "that", "the",
    "their", "this", "to", "what", "when", "where", "which", "who", "why", "with",
}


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
    text = re.sub(r"\s+", " ", text or "").strip()
    return text


def _tokenize(text: str) -> list[str]:
    """Return lowercase alphanumeric tokens excluding common stop words."""
    tokens = re.findall(r"[a-zA-Z0-9\*\+\-]+", text.lower())
    return [tok for tok in tokens if tok not in STOP_WORDS and len(tok) > 1]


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
    """TF-IDF + Cosine Similarity retriever enhanced with domain keyword overlap."""

    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self.matrix = (
            self.vectorizer.fit_transform([c.text for c in chunks]) if chunks else None
        )

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        """Return the top-k most relevant document chunks for a natural-language query."""
        if not self.chunks or self.matrix is None or not query.strip():
            return []

        q_vec = self.vectorizer.transform([query])
        tfidf_scores = cosine_similarity(q_vec, self.matrix).flatten()
        q_tokens = set(_tokenize(query))

        combined_scores = np.zeros(len(self.chunks), dtype=float)
        for idx, chunk in enumerate(self.chunks):
            c_tokens = set(_tokenize(chunk.text))
            overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            combined_scores[idx] = 0.78 * float(tfidf_scores[idx]) + 0.22 * overlap

        top_indices = np.argsort(combined_scores)[::-1][:top_k]
        return [
            RetrievalResult(chunk=self.chunks[i], score=round(float(combined_scores[i]), 4))
            for i in top_indices
            if combined_scores[i] > 0.01
        ]


def _split_sentences(text: str) -> list[str]:
    """Split a paragraph into clean prose sentences, skipping metadata labels."""
    cleaned = re.sub(r"Key Terms:\s*[^.]+\.", "", text)
    cleaned = re.sub(r"Chapter \d+:\s*[^\n.]+", "", cleaned)
    parts = re.split(r"(?<=[.!?])\s+", cleaned.strip())
    return [
        p.strip()
        for p in parts
        if len(p.strip().split()) >= 7 and not p.strip().endswith((").", "(Beginner).", "(Intermediate).", "(Advanced)."))
    ]


def synthesize_local_answer(query: str, results: list[RetrievalResult]) -> dict[str, Any]:
    """Synthesize a grounded, citation-backed answer from retrieved PDF chunks."""
    if not results:
        return {
            "answer": (
                "I could not find strong matching evidence for that question in the loaded PDF. "
                "Try rephrasing your question with key terms from the document or upload a relevant PDF."
            ),
            "key_points": [],
            "citations": [],
            "confidence": 0.0,
            "engine": "Smart Local RAG (TF-IDF + Sentence Synthesis)",
        }

    q_tokens = set(_tokenize(query))
    scored_sentences: list[tuple[float, int, str, str]] = []
    seen_sentences: set[str] = set()

    for rank, res in enumerate(results):
        rank_weight = 1.0 / (1.0 + 0.25 * rank)
        for sent in _split_sentences(res.chunk.text):
            norm = sent.lower()
            if norm in seen_sentences:
                continue
            seen_sentences.add(norm)
            s_tokens = set(_tokenize(sent))
            overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
            sent_score = (0.65 * overlap + 0.35 * res.score) * rank_weight
            scored_sentences.append((sent_score, res.chunk.page_number, res.chunk.source_name, sent))

    scored_sentences.sort(key=lambda item: item[0], reverse=True)
    top_sentences = scored_sentences[:4]

    if not top_sentences:
        lead = results[0].chunk
        return {
            "answer": lead.text,
            "key_points": [f"Extracted from {lead.source_name}, Page {lead.page_number}."],
            "citations": sorted({(r.chunk.source_name, r.chunk.page_number) for r in results}),
            "confidence": round(min(99.0, results[0].score * 140), 1),
            "engine": "Smart Local RAG (TF-IDF + Sentence Synthesis)",
        }

    direct_answer = " ".join(item[3] for item in top_sentences[:2])
    key_points = [f"{item[3]} *(Page {item[1]})*" for item in top_sentences[1:4]]
    citations = sorted({(r.chunk.source_name, r.chunk.page_number) for r in results})
    confidence = round(min(98.5, max(25.0, results[0].score * 155)), 1)

    return {
        "answer": direct_answer,
        "key_points": key_points,
        "citations": citations,
        "confidence": confidence,
        "engine": "Smart Local RAG (TF-IDF + Sentence Synthesis)",
    }


def _build_grounded_prompt(query: str, results: list[RetrievalResult]) -> str:
    """Create a strict grounded RAG prompt with page citations."""
    context_blocks = [
        f"[{r.chunk.source_name} - Page {r.chunk.page_number}]\n{r.chunk.text}"
        for r in results
    ]
    context_str = "\n\n".join(context_blocks)
    return (
        "You are an academic AI Study Assistant. Answer the student's question using ONLY "
        "the PDF excerpts below. Cite page numbers like [Page X]. If the excerpts lack the answer, "
        "state that clearly.\n\n"
        f"PDF EXCERPTS:\n{context_str}\n\n"
        f"QUESTION: {query}\n\n"
        "CONCISE STUDY ANSWER:"
    )


def generate_answer(
    query: str,
    results: list[RetrievalResult],
    mode: str = "Smart Local RAG (Offline)",
    ollama_model: str = "llama3.2",
    cloud_provider: str = "Gemini",
    api_key: str = "",
) -> dict[str, Any]:
    """Generate an answer using the chosen engine, falling back cleanly to Local RAG if unavailable."""
    local_out = synthesize_local_answer(query, results)
    if not results or mode == "Smart Local RAG (Offline)":
        return local_out

    prompt = _build_grounded_prompt(query, results)

    if mode == "Local LLM (Ollama)":
        if ollama is None:
            local_out["engine"] = "Local RAG (ollama package unavailable)"
            return local_out
        try:
            response = ollama.chat(
                model=ollama_model.strip() or "llama3.2",
                messages=[{"role": "user", "content": prompt}],
            )
            content = response["message"]["content"].strip()
            if content:
                local_out["answer"] = content
                local_out["engine"] = f"Local LLM via Ollama ({ollama_model})"
                return local_out
        except Exception as exc:
            local_out["engine"] = f"Smart Local RAG (Ollama fallback: {exc})"
            return local_out

    if mode == "Cloud API (Gemini / OpenAI)":
        if not api_key.strip():
            local_out["engine"] = "Smart Local RAG (Provide API key for Cloud LLM)"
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

    # Pick representative chunks evenly distributed across pages
    step = max(1, len(chunks) // max_items)
    selected_chunks = chunks[::step][:max_items]

    summary_points: list[str] = []
    flashcards: list[dict[str, Any]] = []
    quiz: list[dict[str, Any]] = []

    # Collect clean candidate sentences across chunks for distractors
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

        # Build a clean flashcard prompt from key concept tokens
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

        # Build a practice MCQ if enough distractor sentences exist from other pages
        distractors = [
            s for pg, s in all_sentences if pg != ch.page_number and s != lead_sent
        ]
        if len(distractors) >= 3:
            options = [lead_sent, distractors[0], distractors[1], distractors[2]]
            # Deterministic rotation so correct option isn't always first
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
        answer_pack = synthesize_local_answer(str(row["question"]), results)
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
