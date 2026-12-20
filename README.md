# 🎓 AI-Powered PDF Question Answering System & Study Assistant

A functional **Generative AI & NLP Web Application** built with **Python**, **Streamlit**, **Scikit-learn**, **PyPDF**, **Plotly**, **Matplotlib**, and **Seaborn**. It enables students to upload PDF textbooks or notes, ask natural-language questions with verifiable page citations, generate active-recall flashcards and practice quizzes, and benchmark retrieval quality against a structured 40-question Study QA dataset.

---

## 📁 Project Folder Structure

```text
AI_PDF_QA_Study_Assistant/
├── app.py                        # Main Streamlit web application (Website UI)
├── qa_engine.py                  # Modular RAG / TF-IDF + LLM Study Assistant engine
├── AI_PDF_QA_Notebook.ipynb      # Jupyter Notebook for EDA, evaluation & visualizations
├── requirements.txt              # All required Python libraries
├── Project_Report.pdf            # Project overview, architecture, metrics & UI screenshots
├── README.md                     # Setup, execution, and GitHub submission guide
├── run_app.bat                   # One-click Windows launcher
├── dataset/
│   └── study_qa_dataset.csv      # 40-row curated AI/ML/GenAI Study QA benchmark dataset
├── sample_pdfs/
│   └── AI_Study_Guide.pdf        # 6-page sample academic PDF for instant testing
└── screenshots/
    ├── 01_home_pdf_qa.png        # Screenshot: PDF Q&A Chat with Page Citations & Chart
    ├── 02_study_assistant.png    # Screenshot: Study Assistant Flashcards & Quiz Mode
    └── 03_analytics_dataset.png  # Screenshot: Dataset Explorer & Benchmark Analytics
```

---

## 🚀 How to Run the Application

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Streamlit Web App
```bash
streamlit run app.py
```
*(Or double-click `run_app.bat` on Windows.)*

The web app will open automatically in your browser at `http://localhost:8501`.

### 3. Optional: Run the Jupyter Notebook
```bash
jupyter notebook AI_PDF_QA_Notebook.ipynb
```

---

## ✨ Key Features
- **PDF Question Answering (RAG)**: Extracts text page-by-page with `pypdf`, splits into overlapping chunks, retrieves top-K passages via `TfidfVectorizer` + `cosine_similarity`, and produces grounded answers with **page citations** and confidence scores.
- **3 AI Answer Modes**:
  - **Smart Local RAG (Offline)** — works out-of-the-box with zero API key or internet required.
  - **Local LLM (Ollama)** — connects to a local Ollama model (e.g., `llama3.2`) for full privacy.
  - **Cloud API (Gemini / OpenAI)** — optional API key support in the sidebar.
- **AI Study Assistant**: Auto-generates **Executive Summaries**, **Active-Recall Flashcards**, and **Interactive Practice MCQ Quizzes** from any uploaded PDF.
- **Dataset Explorer & Visual Analytics**: Interactive **Plotly** charts, **Matplotlib/Seaborn** coverage heatmap, and live **Recall@3** & **Token F1** benchmark evaluation on `dataset/study_qa_dataset.csv`.

---

## 📦 GitHub Submission Checklist
- [x] Complete source code (`app.py`, `qa_engine.py`, `AI_PDF_QA_Notebook.ipynb`)
- [x] Dataset file (`dataset/study_qa_dataset.csv`)
- [x] `requirements.txt`
- [x] `Project_Report.pdf` (overview + real UI and output screenshots)
- [x] Working and tested Streamlit application

### Uploading to GitHub
1. Create a new **public** repository on GitHub (e.g., `AI-PDF-QA-Study-Assistant`).
2. Inside this folder, run:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: AI PDF Q&A & Study Assistant"
   git branch -M main
   git remote add origin https://github.com/<YOUR_USERNAME>/AI-PDF-QA-Study-Assistant.git
   git push -u origin main
   ```
3. Copy your public repository URL for final submission.
