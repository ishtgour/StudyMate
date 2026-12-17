# StudyMate AI — Intelligent Adaptive RAG System

An AI-powered study workspace that transforms PDF and TXT notes into grounded answers, summaries, quizzes, and flashcards. Built as a **Skill Internship Program (SIP30031: Generative AI & AI Automation)** project at **Madhav Institute of Technology & Science (MITS), Gwalior**.

Instead of using a one-size-fits-all retrieval pipeline, StudyMate AI features an **Adaptive Query Router** that analyzes every user question and dynamically selects between **Keyword Search (BM25)**, **Vector Search (FAISS)**, and **Hybrid Search (Reciprocal Rank Fusion)**—returning answers with a **strategy badge** and **exact page-level citations**.

---

## Features

- **Adaptive Query Routing:** Automatically chooses the best retrieval strategy per query:
  - **Keyword (BM25):** Exact terms, years, codes, section numbers, acronyms, and definitions.
  - **Vector (FAISS):** Open-ended, conceptual, and overview-style questions.
  - **Hybrid (BM25 + FAISS via RRF):** Comparative or multi-part queries mixing specific terms with conceptual intent.
- **Source Citations:** Displays exact page numbers, chunk IDs, and snippets under every AI answer.
- **AI Summarizer:** Generates structured summaries (`Short`, `Medium`, `Detailed`).
- **Quiz Generator:** Auto-graded multiple-choice questions with explanations and score breakdown.
- **Interactive Flashcards:** Flip cards with shuffle and restart controls for active recall.
- **Modern UI:** Notion-inspired web interface with Light/Dark mode and responsive layout.

---

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn (`server.py` single-file architecture)
- **LLM & Embeddings:** Google Gemini API (`google-genai` SDK)
  - Generation: `gemini-3.1-flash-lite`
  - Embeddings: `gemini-embedding-001`
- **Vector Search:** FAISS (`faiss-cpu`, `IndexFlatL2`) + NumPy
- **Keyword Search:** BM25 (`rank-bm25`, `BM25Okapi`)
- **Hybrid Fusion:** Reciprocal Rank Fusion (RRF)
- **Frontend:** HTML5, CSS3, JavaScript (served directly by FastAPI)
- **Config:** `python-dotenv` (`.env` key management)

---

## Project Structure

```text
├── server.py           # FastAPI backend + Adaptive RAG pipeline (FAISS + BM25 + RRF)
├── index.html          # Notion-inspired StudyMate AI frontend
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
└── .gitignore
