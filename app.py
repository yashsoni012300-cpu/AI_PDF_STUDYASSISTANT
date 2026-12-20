"""AI-Powered PDF Question Answering System & Educational Study Assistant (Streamlit App)."""
from __future__ import annotations

import io
import os
import uuid

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st

from qa_engine import (
    DocumentChunk,
    LocalRAGIndex,
    chunk_pages,
    evaluate_on_dataset,
    extract_text_from_pdf,
    generate_answer,
    generate_study_materials,
    get_ollama_models,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PDF_PATH = os.path.join(BASE_DIR, "sample_pdfs", "AI_Study_Guide.pdf")
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "study_qa_dataset.csv")

st.set_page_config(
    page_title="PDF Q&A & Study Assistant",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """Load the structured Study QA benchmark dataset CSV."""
    if os.path.exists(DATASET_PATH):
        return pd.read_csv(DATASET_PATH)
    return pd.DataFrame()


@st.cache_resource(show_spinner=False)
def build_index_from_files(
    file_blobs: tuple[tuple[str, bytes], ...],
    chunk_size: int,
    overlap: int,
) -> tuple[LocalRAGIndex, list[DocumentChunk], dict[str, int]]:
    """Extract PDF pages, chunk text, and construct a LocalRAGIndex."""
    all_chunks: list[DocumentChunk] = []
    page_counts: dict[str, int] = {}

    for name, raw_bytes in file_blobs:
        pages = extract_text_from_pdf(io.BytesIO(raw_bytes))
        page_counts[name] = len(pages)
        all_chunks.extend(chunk_pages(pages, name, chunk_size=chunk_size, overlap=overlap))

    return LocalRAGIndex(all_chunks), all_chunks, page_counts


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []


def clear_chat() -> None:
    """Reset chat history."""
    st.session_state.messages = []


def render_sidebar() -> dict:
    """Render a clean, minimal sidebar for PDF upload and AI engine selection."""
    with st.sidebar:
        st.header("PDF & AI settings", icon=":material/settings:")

        uploaded_files = st.file_uploader(
            "Upload your PDF",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload notes, textbooks, or research papers. Your uploaded PDFs are answered directly.",
        )

        # Automatically switch away from the sample PDF once the user uploads their own PDF
        use_sample_pdf = st.toggle(
            "Use sample AI Study Guide",
            value=(not bool(uploaded_files)),
            help="Turn on to explore with the built-in 6-page AI Study Guide PDF.",
        )

        engine_mode = st.selectbox(
            "Answer engine",
            [
                "Smart Local RAG (Offline)",
                "Local LLM (Ollama)",
                "Cloud API (Gemini / OpenAI)",
            ],
            index=0,
        )

        ollama_model = "llama3.2"
        cloud_provider = "Gemini"
        api_key = ""

        if engine_mode == "Local LLM (Ollama)":
            available_models = get_ollama_models()
            if available_models:
                ollama_model = st.selectbox("Ollama model", available_models)
            else:
                ollama_model = st.text_input("Ollama model name", value="llama3.2")
                st.caption("Ollama service not detected locally; will fall back to Smart Local RAG.")
        elif engine_mode == "Cloud API (Gemini / OpenAI)":
            cloud_provider = st.segmented_control(
                "Provider",
                ["Gemini", "OpenAI"],
                default="Gemini",
            ) or "Gemini"
            api_key = st.text_input("API key", type="password", placeholder="Paste your API key")

        with st.expander("Retrieval settings", icon=":material/tune:"):
            top_k = st.slider("Source passages (Top-K)", min_value=2, max_value=6, value=4)
            chunk_size = st.slider("Passage size (words)", min_value=80, max_value=200, value=120, step=20)
            overlap = st.slider("Passage overlap (words)", min_value=15, max_value=60, value=30, step=5)

        st.button(
            "New chat",
            icon=":material/edit_square:",
            width="stretch",
            on_click=clear_chat,
        )

    return {
        "uploaded_files": uploaded_files,
        "use_sample_pdf": use_sample_pdf,
        "engine_mode": engine_mode,
        "ollama_model": ollama_model,
        "cloud_provider": cloud_provider,
        "api_key": api_key,
        "top_k": top_k,
        "chunk_size": chunk_size,
        "overlap": overlap,
    }


def _render_assistant_message(msg: dict) -> None:
    """Render an assistant reply with grounded citations and optional source excerpts."""
    st.markdown(msg["content"])

    if points := msg.get("key_points"):
        for pt in points:
            st.markdown(f"- {pt}")

    if citations := msg.get("citations"):
        badges = " ".join(f":blue-badge[{src} • Page {pg}]" for src, pg in citations)
        st.markdown(badges)

    if sources := msg.get("sources"):
        conf = msg.get("confidence", 0.0)
        engine = msg.get("engine", "Smart Local RAG")
        with st.expander(f"View source excerpts (Confidence: {conf}%)", icon=":material/menu_book:"):
            st.caption(f"Answered with: {engine}")
            for rank, item in enumerate(sources, start=1):
                st.markdown(
                    f"**#{rank} — {item['source']} (Page {item['page']})** · Relevance `{item['score']:.2f}`"
                )
                st.caption(item["text"])


def render_qa_view(
    index: LocalRAGIndex,
    chunks: list[DocumentChunk],
    page_counts: dict[str, int],
    cfg: dict,
) -> None:
    """Render a clean ChatGPT/NotebookLM-style PDF Q&A workspace."""
    if not chunks:
        st.info(
            "Upload a PDF in the sidebar or turn on **Use sample AI Study Guide** to start asking questions.",
            title="No PDF loaded yet",
            icon=":material/upload_file:",
        )
        return

    loaded_summary = ", ".join(f"{name} ({pg} pages)" for name, pg in page_counts.items())
    st.caption(f":green-badge[Ready] Loaded: {loaded_summary} · {len(chunks)} searchable passages")

    suggestions = {
        ":blue[:material/summarize:] Summarize this PDF": "Summarize this PDF",
        ":green[:material/help:] What is RAG?": "What is Retrieval-Augmented Generation (RAG) and why is it used?",
        ":violet[:material/neurology:] Explain Backpropagation": "Explain the relationship between Gradient Descent and Backpropagation.",
        ":orange[:material/find_in_page:] What is on page 4?": "What is covered on page 4?",
    }

    # Replay chat history cleanly
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                _render_assistant_message(msg)
                st.feedback("thumbs", key=f"feedback_{msg['id']}")

    prompt = st.chat_input("Ask any question about your PDF...")

    # Show starter pills only before the first message
    if not st.session_state.messages:
        with st.container(border=True):
            st.markdown("**Try a quick question or type your own below:**")
            picked = st.pills(
                "Starter questions",
                list(suggestions.keys()),
                label_visibility="collapsed",
                key="starter_pills",
            )
            if picked:
                prompt = suggestions[picked]

    if prompt:
        st.session_state.messages.append(
            {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
        )
        with st.chat_message("user"):
            st.markdown(prompt)

        results = index.retrieve(prompt, top_k=cfg["top_k"])
        ans = generate_answer(
            prompt,
            results,
            mode=cfg["engine_mode"],
            ollama_model=cfg["ollama_model"],
            cloud_provider=cfg["cloud_provider"],
            api_key=cfg["api_key"],
            all_chunks=chunks,
        )

        assistant_msg = {
            "id": uuid.uuid4().hex,
            "role": "assistant",
            "content": ans["answer"],
            "key_points": ans["key_points"],
            "citations": ans["citations"],
            "confidence": ans["confidence"],
            "engine": ans["engine"],
            "sources": [
                {
                    "source": r.chunk.source_name,
                    "page": r.chunk.page_number,
                    "score": r.score,
                    "text": r.chunk.text,
                }
                for r in results
            ],
        }
        st.session_state.messages.append(assistant_msg)
        st.rerun()


def render_study_tools_view(chunks: list[DocumentChunk]) -> None:
    """Render auto-generated summaries, active-recall flashcards, and practice quiz."""
    st.subheader("Study tools from your PDF", icon=":material/school:")
    if not chunks:
        st.info("Load a PDF in the sidebar to generate summaries, flashcards, and a quiz.", icon=":material/info:")
        return

    num_items = st.slider("Number of study cards / questions", 3, 8, 6)
    materials = generate_study_materials(chunks, max_items=num_items)

    mode = st.segmented_control(
        "Study mode",
        ["Summary", "Flashcards", "Practice quiz"],
        default="Summary",
        label_visibility="collapsed",
    ) or "Summary"

    if mode == "Summary":
        with st.container(border=True):
            st.markdown("**Key highlights by page**")
            for bullet in materials["summary"]:
                st.markdown(f"- {bullet}")

    elif mode == "Flashcards":
        cols = st.columns(2)
        for idx, card in enumerate(materials["flashcards"]):
            with cols[idx % 2]:
                with st.container(border=True):
                    st.caption(f"Flashcard #{card['id']} · Page {card['page']}")
                    st.markdown(f"**{card['front']}**")
                    with st.expander("Reveal answer"):
                        st.write(card["back"])

    else:
        quiz_items = materials["quiz"]
        if not quiz_items:
            st.warning("Upload a multi-page PDF to generate multiple-choice questions.")
            return

        user_answers = {}
        for q in quiz_items:
            with st.container(border=True):
                user_answers[q["id"]] = st.radio(
                    f"Q{q['id']} (Page {q['page']}): {q['question']}",
                    q["options"],
                    index=None,
                    key=f"quiz_q_{q['id']}",
                )

        if st.button("Check answers", type="primary", icon=":material/check_circle:"):
            correct_count = 0
            for q in quiz_items:
                if user_answers.get(q["id"]) == q["correct"]:
                    correct_count += 1
                    st.success(f"Q{q['id']}: Correct! (Page {q['page']})")
                else:
                    st.error(f"Q{q['id']}: Review Page {q['page']} — {q['correct']}")
            pct = round(100 * correct_count / len(quiz_items), 1)
            st.metric("Quiz score", f"{correct_count} / {len(quiz_items)}", f"{pct}%")


def render_analytics_view(df: pd.DataFrame, index: LocalRAGIndex) -> None:
    """Render dataset explorer, visualizations, and live RAG benchmark evaluation."""
    st.subheader("Dataset explorer & benchmark analytics", icon=":material/analytics:")
    if df.empty:
        st.warning(f"Dataset file not found at `{DATASET_PATH}`.")
        return

    fcol1, fcol2, fcol3 = st.columns([1.2, 1.2, 1.6])
    categories = ["All"] + sorted(df["category"].unique().tolist())
    difficulties = ["All"] + sorted(df["difficulty"].unique().tolist())
    sel_cat = fcol1.selectbox("Category", categories)
    sel_diff = fcol2.selectbox("Difficulty", difficulties)
    search_kw = fcol3.text_input("Search topic or keyword", placeholder="e.g., transformer, tfidf")

    filtered = df.copy()
    if sel_cat != "All":
        filtered = filtered[filtered["category"] == sel_cat]
    if sel_diff != "All":
        filtered = filtered[filtered["difficulty"] == sel_diff]
    if search_kw.strip():
        mask = (
            filtered["topic"].str.contains(search_kw, case=False, na=False)
            | filtered["question"].str.contains(search_kw, case=False, na=False)
            | filtered["keywords"].str.contains(search_kw, case=False, na=False)
        )
        filtered = filtered[mask]

    with st.container(horizontal=True):
        st.metric("Questions shown", len(filtered), border=True)
        st.metric("Subject categories", filtered["category"].nunique(), border=True)
        st.metric("Source pages", filtered["page_number"].nunique(), border=True)

    c1, c2 = st.columns(2)
    with c1:
        cat_counts = filtered["category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]
        fig_cat = px.bar(
            cat_counts,
            x="Count",
            y="Category",
            orientation="h",
            color="Category",
            title="Questions by category",
            text="Count",
        )
        fig_cat.update_layout(showlegend=False, height=330)
        st.plotly_chart(
            fig_cat,
            width="stretch",
            alt="Horizontal bar chart of study questions across AI and computer science categories.",
        )

    with c2:
        diff_counts = filtered["difficulty"].value_counts().reset_index()
        diff_counts.columns = ["Difficulty", "Count"]
        fig_diff = px.pie(
            diff_counts,
            names="Difficulty",
            values="Count",
            hole=0.45,
            title="Difficulty breakdown",
        )
        fig_diff.update_layout(height=330)
        st.plotly_chart(
            fig_diff,
            width="stretch",
            alt="Donut chart showing Beginner, Intermediate, and Advanced question proportions.",
        )

    st.markdown("**Category vs. difficulty coverage (Seaborn & Matplotlib)**")
    pivot = pd.crosstab(df["category"], df["difficulty"])
    fig_mpl, ax = plt.subplots(figsize=(8.5, 3.0))
    sns.heatmap(pivot, annot=True, fmt="d", cmap="YlGnBu", linewidths=0.6, ax=ax)
    ax.set_xlabel("Difficulty level")
    ax.set_ylabel("Subject category")
    plt.tight_layout()
    st.pyplot(
        fig_mpl,
        alt="Heatmap showing question counts across 6 AI categories and 3 difficulty levels.",
    )
    plt.close(fig_mpl)

    if index.chunks:
        st.markdown("**Live RAG retrieval evaluation on benchmark dataset**")
        eval_df = evaluate_on_dataset(df, index, top_k=3)
        hit_rate = round(100 * eval_df["page_hit_at_k"].mean(), 1)
        avg_sim = round(eval_df["similarity_score"].mean(), 3)
        avg_f1 = round(eval_df["token_f1"].mean(), 3)

        with st.container(horizontal=True):
            st.metric("Retrieval hit rate (Recall@3)", f"{hit_rate}%", border=True)
            st.metric("Mean cosine similarity", avg_sim, border=True)
            st.metric("Mean answer Token F1", avg_f1, border=True)

    st.dataframe(
        filtered[["id", "category", "topic", "difficulty", "page_number", "question", "ground_truth_answer"]],
        width="stretch",
        height=280,
        alt="Filtered benchmark study questions and ground-truth answers.",
    )
    st.download_button(
        "Download filtered dataset (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_study_qa_dataset.csv",
        mime="text/csv",
        icon=":material/download:",
    )


def render_checklist_view() -> None:
    """Render project architecture overview and submission file verification."""
    st.subheader("Project architecture & submission checklist", icon=":material/checklist:")

    st.markdown(
        """
        1. **PDF parsing (`pypdf`)**: Extracts page-by-page text with exact page numbers.
        2. **Overlapping chunking**: Splits pages into 120-word windows with 30-word overlap.
        3. **Hybrid retrieval (`scikit-learn`)**: Combines word n-gram TF-IDF, character n-gram TF-IDF, and stemmed keyword overlap.
        4. **Grounded synthesis**: Answers specific questions, broad summaries, or page-specific queries with page citations.
        """
    )

    required_files = [
        ("Python web application (`app.py`)", os.path.join(BASE_DIR, "app.py")),
        ("Modular RAG engine (`qa_engine.py`)", os.path.join(BASE_DIR, "qa_engine.py")),
        ("Jupyter Notebook (`AI_PDF_QA_Notebook.ipynb`)", os.path.join(BASE_DIR, "AI_PDF_QA_Notebook.ipynb")),
        ("Dataset file (`dataset/study_qa_dataset.csv`)", DATASET_PATH),
        ("Requirements file (`requirements.txt`)", os.path.join(BASE_DIR, "requirements.txt")),
        ("Project report (`Project_Report.pdf`)", os.path.join(BASE_DIR, "Project_Report.pdf")),
        ("Sample PDF (`sample_pdfs/AI_Study_Guide.pdf`)", DEFAULT_PDF_PATH),
    ]

    status_rows = [
        {
            "Deliverable": label,
            "Status": "Ready" if os.path.exists(path) else "Missing",
            "Size (KB)": round(os.path.getsize(path) / 1024, 1) if os.path.exists(path) else 0.0,
        }
        for label, path in required_files
    ]
    st.table(
        pd.DataFrame(status_rows),
        alt="Verification table of mandatory AI project submission files.",
    )


def main() -> None:
    """Main Streamlit entrypoint."""
    init_session_state()
    cfg = render_sidebar()

    st.title("PDF Q&A & Study Assistant", anchor=False)
    st.caption("Upload any PDF or use the sample Study Guide to ask questions, generate flashcards, and view analytics.")

    nav_options = [
        ":material/chat: Ask PDF",
        ":material/school: Study tools",
        ":material/analytics: Dataset & charts",
        ":material/checklist: Submission info",
    ]
    view_map = {
        "qa": nav_options[0],
        "study": nav_options[1],
        "analytics": nav_options[2],
        "checklist": nav_options[3],
    }
    requested_view = st.query_params.get("view", "qa")
    default_nav = view_map.get(requested_view, nav_options[0])

    active_nav = st.segmented_control(
        "Section",
        nav_options,
        default=default_nav,
        label_visibility="collapsed",
    ) or nav_options[0]

    file_blobs: list[tuple[str, bytes]] = []
    if cfg["uploaded_files"]:
        for uf in cfg["uploaded_files"]:
            file_blobs.append((uf.name, uf.getvalue()))
    if cfg["use_sample_pdf"] and os.path.exists(DEFAULT_PDF_PATH):
        with open(DEFAULT_PDF_PATH, "rb") as f:
            file_blobs.append(("AI_Study_Guide.pdf", f.read()))

    index, chunks, page_counts = build_index_from_files(
        tuple(file_blobs), cfg["chunk_size"], cfg["overlap"]
    )
    df = load_dataset()

    if active_nav == nav_options[0]:
        render_qa_view(index, chunks, page_counts, cfg)
    elif active_nav == nav_options[1]:
        render_study_tools_view(chunks)
    elif active_nav == nav_options[2]:
        render_analytics_view(df, index)
    else:
        render_checklist_view()


if __name__ == "__main__":
    main()
