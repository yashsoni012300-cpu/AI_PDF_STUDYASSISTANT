"""AI-Powered PDF Question Answering System & Educational Study Assistant (Streamlit App)."""
from __future__ import annotations

import os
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
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PDF_PATH = os.path.join(BASE_DIR, "sample_pdfs", "AI_Study_Guide.pdf")
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "study_qa_dataset.csv")

st.set_page_config(
    page_title="AI PDF Q&A & Study Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for clean, modern academic GenAI UI
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 55%, #0EA5E9 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.18);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #FFFFFF;
    }
    .hero-banner p {
        margin: 0.35rem 0 0 0;
        font-size: 0.98rem;
        color: #E0F2FE;
    }
    .answer-card {
        background: #F8FAFC;
        border-left: 5px solid #2563EB;
        padding: 1.15rem 1.3rem;
        border-radius: 10px;
        margin: 0.75rem 0;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
        color: #0F172A;
    }
    .citation-pill {
        display: inline-block;
        background: #DBEAFE;
        color: #1E40AF;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-top: 0.35rem;
    }
    .flashcard-box {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-top: 4px solid #0EA5E9;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        color: #0F172A;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """Load the structured Study QA dataset CSV."""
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
    import io

    all_chunks: list[DocumentChunk] = []
    page_counts: dict[str, int] = {}

    for name, raw_bytes in file_blobs:
        pages = extract_text_from_pdf(io.BytesIO(raw_bytes))
        page_counts[name] = len(pages)
        all_chunks.extend(chunk_pages(pages, name, chunk_size=chunk_size, overlap=overlap))

    index = LocalRAGIndex(all_chunks)
    return index, all_chunks, page_counts


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "qa_history" not in st.session_state:
        st.session_state.qa_history = []
    if "demo_seeded" not in st.session_state:
        st.session_state.demo_seeded = False
    if "quiz_submitted" not in st.session_state:
        st.session_state.quiz_submitted = False


def render_sidebar() -> dict:
    """Render sidebar controls and return configuration dictionary."""
    with st.sidebar:
        st.header("⚙️ Configuration")

        st.subheader("1. PDF Document Source")
        uploaded_files = st.file_uploader(
            "Upload PDF textbook, notes, or paper",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more PDF files to ask questions and generate study tools.",
        )
        use_sample_pdf = st.checkbox(
            "Include Built-in AI Study Guide PDF",
            value=(not uploaded_files),
            help="Loads the included 6-page AI/ML/GenAI Study Guide PDF for instant testing.",
        )

        st.subheader("2. AI Answer Engine")
        engine_mode = st.selectbox(
            "Select GenAI Mode",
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
            ollama_model = st.text_input("Ollama Model Name", value="llama3.2")
            st.caption("Requires local Ollama service running; falls back cleanly to Local RAG if offline.")
        elif engine_mode == "Cloud API (Gemini / OpenAI)":
            cloud_provider = st.radio("Provider", ["Gemini", "OpenAI"], horizontal=True)
            api_key = st.text_input("API Key", type="password", placeholder="Paste API key (optional)")

        st.subheader("3. Retrieval Tuning")
        top_k = st.slider("Top-K Source Chunks", min_value=2, max_value=6, value=3)
        chunk_size = st.slider("Chunk Size (words)", min_value=80, max_value=200, value=120, step=20)
        overlap = st.slider("Chunk Overlap (words)", min_value=15, max_value=60, value=30, step=5)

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


def render_qa_tab(index: LocalRAGIndex, chunks: list[DocumentChunk], cfg: dict) -> None:
    """Render the interactive PDF Question Answering interface."""
    st.subheader("💬 Ask Questions from Your PDF")

    sample_questions = [
        "What is Retrieval-Augmented Generation (RAG) and why is it used for PDF Q&A?",
        "Explain the relationship between Gradient Descent and Backpropagation.",
        "How does TF-IDF work in NLP and document retrieval?",
        "What is the main difference between Supervised and Unsupervised Learning?",
    ]

    st.caption("Quick sample prompts:")
    cols = st.columns(2)
    selected_sample = None
    for idx, q in enumerate(sample_questions):
        if cols[idx % 2].button(f"✨ {q}", key=f"sample_q_{idx}", use_container_width=True):
            selected_sample = q

    with st.form("qa_form", clear_on_submit=False):
        user_query = st.text_input(
            "Enter your question:",
            value=selected_sample or "",
            placeholder="e.g., How does self-attention in Transformers improve over RNNs?",
        )
        submitted = st.form_submit_button("Ask AI Assistant 🚀", type="primary")

    active_query = selected_sample if selected_sample else (user_query if submitted else "")

    # Seed one real initial example on first load so the dashboard is immediately informative
    if not st.session_state.demo_seeded and chunks and not active_query:
        active_query = sample_questions[0]
        st.session_state.demo_seeded = True

    if active_query and chunks:
        results = index.retrieve(active_query, top_k=cfg["top_k"])
        ans = generate_answer(
            active_query,
            results,
            mode=cfg["engine_mode"],
            ollama_model=cfg["ollama_model"],
            cloud_provider=cfg["cloud_provider"],
            api_key=cfg["api_key"],
        )
        st.session_state.qa_history.insert(
            0, {"query": active_query, "response": ans, "results": results}
        )
        st.session_state.qa_history = st.session_state.qa_history[:10]

    if not chunks:
        st.info("Upload a PDF or enable the Built-in AI Study Guide PDF in the sidebar to begin.")
        return

    if st.session_state.qa_history:
        latest = st.session_state.qa_history[0]
        resp = latest["response"]
        res_list = latest["results"]

        st.markdown(f"**Question:** {latest['query']}")
        citations_html = "".join(
            f"<span class='citation-pill'>📄 {src} — Page {pg}</span>"
            for src, pg in resp["citations"]
        )
        st.markdown(
            f"""
            <div class="answer-card">
                <div style="font-size:0.82rem; color:#475569; margin-bottom:0.4rem;">
                    <b>Engine:</b> {resp['engine']} &nbsp;|&nbsp;
                    <b>Confidence:</b> {resp['confidence']}%
                </div>
                <div style="font-size:1.03rem; line-height:1.55;">{resp['answer']}</div>
                <div style="margin-top:0.5rem;">{citations_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if resp["key_points"]:
            with st.expander("📌 Supporting Key Takeaways", expanded=True):
                for pt in resp["key_points"]:
                    st.markdown(f"- {pt}")

        col_left, col_right = st.columns([1.15, 1])
        with col_left:
            st.markdown("#### 🔍 Retrieved Source Evidence")
            for rank, item in enumerate(res_list, start=1):
                with st.expander(
                    f"#{rank} | {item.chunk.source_name} (Page {item.chunk.page_number}) "
                    f"— Relevance: {item.score:.3f}",
                    expanded=(rank == 1),
                ):
                    st.write(item.chunk.text)

        with col_right:
            if res_list:
                st.markdown("#### 📈 Chunk Similarity Scores")
                score_df = pd.DataFrame(
                    [
                        {
                            "Chunk": f"P{r.chunk.page_number} ({r.chunk.chunk_id.split('_')[-1]})",
                            "Similarity Score": r.score,
                            "Page": f"Page {r.chunk.page_number}",
                        }
                        for r in res_list
                    ]
                )
                fig = px.bar(
                    score_df,
                    x="Chunk",
                    y="Similarity Score",
                    color="Page",
                    text="Similarity Score",
                    title="Top-K Chunk Relevance",
                    color_discrete_sequence=px.colors.qualitative.Set2,
                )
                fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
                fig.update_layout(height=320, margin=dict(t=40, b=20, l=20, r=20))
                st.plotly_chart(fig, use_container_width=True)

        if len(st.session_state.qa_history) > 1:
            with st.expander("🕘 Previous Q&A Session History"):
                for item in st.session_state.qa_history[1:]:
                    st.markdown(f"**Q:** {item['query']}")
                    st.caption(
                        f"A ({item['response']['confidence']}%): {item['response']['answer']}"
                    )
                    st.divider()


def render_study_assistant_tab(chunks: list[DocumentChunk]) -> None:
    """Render auto-generated summaries, active-recall flashcards, and interactive MCQs."""
    st.subheader("🎓 AI Study Assistant: Summaries, Flashcards & Practice Quiz")
    if not chunks:
        st.info("Load a PDF in the sidebar to generate personalized study materials.")
        return

    num_items = st.slider("Number of study cards / quiz questions", 3, 8, 6)
    materials = generate_study_materials(chunks, max_items=num_items)

    subtab_sum, subtab_fc, subtab_quiz = st.tabs(
        ["📝 Executive Summary", "🃏 Active-Recall Flashcards", "🧠 Practice Quiz (MCQs)"]
    )

    with subtab_sum:
        st.markdown("### Key Document Highlights")
        for bullet in materials["summary"]:
            st.markdown(f"- {bullet}")

    with subtab_fc:
        st.markdown("### Click to Reveal Study Flashcard Answers")
        fc_cols = st.columns(2)
        for idx, card in enumerate(materials["flashcards"]):
            with fc_cols[idx % 2]:
                st.markdown(
                    f"""
                    <div class="flashcard-box">
                        <b>Flashcard #{card['id']} • Page {card['page']}</b><br/>
                        <span>{card['front']}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.expander("Reveal Answer"):
                    st.write(card["back"])

    with subtab_quiz:
        st.markdown("### Test Your Understanding")
        quiz_items = materials["quiz"]
        if not quiz_items:
            st.warning("Upload a longer multi-page PDF to generate multiple-choice questions.")
            return

        user_answers = {}
        for q in quiz_items:
            user_answers[q["id"]] = st.radio(
                f"Q{q['id']} (Page {q['page']}): {q['question']}",
                q["options"],
                index=None,
                key=f"quiz_q_{q['id']}",
            )

        if st.button("Grade Practice Quiz ✅", type="primary"):
            correct_count = 0
            for q in quiz_items:
                chosen = user_answers.get(q["id"])
                if chosen == q["correct"]:
                    correct_count += 1
                    st.success(f"Q{q['id']}: Correct! (Reference: Page {q['page']})")
                else:
                    st.error(
                        f"Q{q['id']}: Review Page {q['page']}. Correct statement: {q['correct']}"
                    )
            pct = round(100 * correct_count / len(quiz_items), 1)
            st.metric("Final Quiz Score", f"{correct_count} / {len(quiz_items)}", f"{pct}%")


def render_analytics_tab(df: pd.DataFrame, index: LocalRAGIndex) -> None:
    """Render dataset exploration, Plotly/Matplotlib/Seaborn visualizations, and RAG evaluation."""
    st.subheader("📊 Study Dataset Explorer & RAG Benchmark Analytics")
    if df.empty:
        st.warning(f"Dataset file not found at `{DATASET_PATH}`.")
        return

    # Filters
    fcol1, fcol2, fcol3 = st.columns([1.2, 1.2, 1.6])
    categories = ["All"] + sorted(df["category"].unique().tolist())
    difficulties = ["All"] + sorted(df["difficulty"].unique().tolist())
    sel_cat = fcol1.selectbox("Filter by Category", categories)
    sel_diff = fcol2.selectbox("Filter by Difficulty", difficulties)
    search_kw = fcol3.text_input("Search Keyword / Topic", placeholder="e.g., transformer, tfidf")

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

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Filtered QA Rows", len(filtered))
    m2.metric("AI/CS Categories", filtered["category"].nunique())
    m3.metric("Source Pages", filtered["page_number"].nunique())
    avg_words = round(filtered["context_passage"].str.split().str.len().mean(), 1) if len(filtered) else 0
    m4.metric("Avg Passage Words", avg_words)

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
            title="Questions by Subject Category (Plotly)",
            text="Count",
        )
        fig_cat.update_layout(showlegend=False, height=340)
        st.plotly_chart(fig_cat, use_container_width=True)

    with c2:
        diff_counts = filtered["difficulty"].value_counts().reset_index()
        diff_counts.columns = ["Difficulty", "Count"]
        fig_diff = px.pie(
            diff_counts,
            names="Difficulty",
            values="Count",
            hole=0.45,
            title="Difficulty Level Distribution (Plotly)",
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        fig_diff.update_layout(height=340)
        st.plotly_chart(fig_diff, use_container_width=True)

    # Matplotlib + Seaborn statistical heatmap
    st.markdown("#### 🎨 Category vs. Difficulty Coverage Heatmap (Seaborn & Matplotlib)")
    pivot = pd.crosstab(df["category"], df["difficulty"])
    fig_mpl, ax = plt.subplots(figsize=(8.5, 3.2))
    sns.heatmap(pivot, annot=True, fmt="d", cmap="YlGnBu", linewidths=0.6, ax=ax)
    ax.set_title("Study QA Benchmark Coverage Matrix")
    ax.set_xlabel("Difficulty Level")
    ax.set_ylabel("Subject Category")
    plt.tight_layout()
    st.pyplot(fig_mpl)
    plt.close(fig_mpl)

    # Live RAG Evaluation against Dataset
    st.markdown("#### 🧪 Live RAG Benchmark Evaluation (Recall@K & Token F1)")
    if index.chunks:
        eval_df = evaluate_on_dataset(df, index, top_k=3)
        hit_rate = round(100 * eval_df["page_hit_at_k"].mean(), 1)
        avg_sim = round(eval_df["similarity_score"].mean(), 3)
        avg_f1 = round(eval_df["token_f1"].mean(), 3)

        e1, e2, e3 = st.columns(3)
        e1.metric("Retrieval Hit Rate (Recall@3)", f"{hit_rate}%")
        e2.metric("Mean Cosine Similarity", avg_sim)
        e3.metric("Mean Answer Token F1", avg_f1)

        by_cat = (
            eval_df.groupby("category", as_index=False)[["page_hit_at_k", "token_f1", "similarity_score"]]
            .mean()
            .round(3)
        )
        by_cat["Recall@3 (%)"] = (by_cat["page_hit_at_k"] * 100).round(1)
        fig_eval = px.bar(
            by_cat,
            x="category",
            y=["token_f1", "similarity_score"],
            barmode="group",
            title="RAG Evaluation Scores by Category (Token F1 vs Cosine Similarity)",
        )
        fig_eval.update_layout(height=340, xaxis_title="Category", yaxis_title="Score (0–1)")
        st.plotly_chart(fig_eval, use_container_width=True)

    st.markdown("#### 📋 Structured Study QA Dataset (`dataset/study_qa_dataset.csv`)")
    st.dataframe(
        filtered[["id", "category", "topic", "difficulty", "page_number", "question", "ground_truth_answer"]],
        use_container_width=True,
        height=300,
    )
    st.download_button(
        "⬇️ Download Filtered Dataset (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_study_qa_dataset.csv",
        mime="text/csv",
    )


def render_submission_tab() -> None:
    """Render architecture overview and mandatory submission checklist verification."""
    st.subheader("ℹ️ Project Architecture & Submission Checklist")

    st.markdown(
        """
        ### System Workflow (RAG Pipeline)
        1. **PDF Ingestion (`pypdf`)**: Extracts page-by-page text while preserving exact page numbers.
        2. **Overlapping Chunking**: Splits long pages into 120-word sliding windows with 30-word overlap.
        3. **Vector Indexing (`Scikit-learn TF-IDF`)**: Converts chunks and queries into n-gram TF-IDF vectors.
        4. **Semantic Retrieval (`Cosine Similarity`)**: Ranks top-K chunks with domain-keyword overlap scoring.
        5. **Grounded Synthesis / LLM**: Produces concise cited answers (Offline Smart RAG, Local Ollama, or Cloud API).
        6. **Study Tools & Analytics**: Generates flashcards, MCQs, Plotly/Seaborn charts, and Recall@3 benchmarks.
        """
    )

    required_files = [
        ("1. Python Source Code (`app.py`)", os.path.join(BASE_DIR, "app.py")),
        ("1b. Modular AI Engine (`qa_engine.py`)", os.path.join(BASE_DIR, "qa_engine.py")),
        ("1c. Jupyter Notebook (`AI_PDF_QA_Notebook.ipynb`)", os.path.join(BASE_DIR, "AI_PDF_QA_Notebook.ipynb")),
        ("2. Dataset File (`dataset/study_qa_dataset.csv`)", DATASET_PATH),
        ("3. Requirements File (`requirements.txt`)", os.path.join(BASE_DIR, "requirements.txt")),
        ("4. Project Report PDF (`Project_Report.pdf`)", os.path.join(BASE_DIR, "Project_Report.pdf")),
        ("5. Sample Study Guide PDF (`sample_pdfs/AI_Study_Guide.pdf`)", DEFAULT_PDF_PATH),
    ]

    status_rows = []
    for label, path in required_files:
        exists = os.path.exists(path)
        size_kb = round(os.path.getsize(path) / 1024, 1) if exists else 0.0
        status_rows.append(
            {
                "Submission Deliverable": label,
                "Status": "✅ Present" if exists else "⏳ Pending",
                "Size (KB)": size_kb,
            }
        )
    st.table(pd.DataFrame(status_rows))


def main() -> None:
    """Main Streamlit entrypoint."""
    init_session_state()
    cfg = render_sidebar()

    st.markdown(
        """
        <div class="hero-banner">
            <h1>🎓 AI-Powered PDF Question Answering & Study Assistant</h1>
            <p>Upload any PDF or explore the built-in AI Study Guide — ask grounded questions with page citations, generate flashcards & quizzes, and inspect RAG evaluation analytics.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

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

    with st.sidebar:
        st.divider()
        st.subheader("📚 Indexed Knowledge Base")
        total_words = sum(c.word_count for c in chunks)
        st.metric("Loaded PDFs", len(page_counts))
        st.metric("Total Pages", sum(page_counts.values()))
        st.metric("Indexed Chunks", len(chunks))
        st.caption(f"Total words indexed: **{total_words:,}**")

    df = load_dataset()
    nav_options = [
        "💬 PDF Q&A Chat",
        "🎓 Study Assistant",
        "📊 Dataset & Analytics",
        "ℹ️ Project Checklist",
    ]
    view_map = {
        "qa": nav_options[0],
        "study": nav_options[1],
        "analytics": nav_options[2],
        "checklist": nav_options[3],
    }
    requested_view = st.query_params.get("view", "qa")
    default_nav = view_map.get(requested_view, nav_options[0])
    active_nav = st.radio(
        "Navigation",
        nav_options,
        index=nav_options.index(default_nav),
        horizontal=True,
        label_visibility="collapsed",
    )
    st.divider()

    if active_nav == nav_options[0]:
        render_qa_tab(index, chunks, cfg)
    elif active_nav == nav_options[1]:
        render_study_assistant_tab(chunks)
    elif active_nav == nav_options[2]:
        render_analytics_tab(df, index)
    else:
        render_submission_tab()


if __name__ == "__main__":
    main()
