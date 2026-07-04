# 📄 Chat with your docs (RAG)

Upload a PDF and ask questions answered **only** from its contents — with
citations back to the exact source passages. Built with **FastAPI + Chroma +
Groq** (free LLM API).

This is **Phase 1** of the build plan: a working end-to-end RAG pipeline.

## How it works

```
PDF → extract text → split into chunks → embed → store in vector DB (Chroma)
                                                         │
question → embed → find similar chunks ──────────────────┘
                          │
            send chunks + question to Groq → answer with [Source N] citations
```

- **Embeddings** run locally and free (Chroma's built-in model) — no embedding API key.
- **Answering** uses the Groq API (free tier) — this is the only part that needs a key.

## Setup

1. **Create a virtual environment & install dependencies**

   ```bash
   cd /Users/dax/Downloads/Code/project/DAKSH_newProject
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Add your free Groq API key**

   ```bash
   cp .env.example .env
   ```

   Then open `.env` and paste your key from
   <https://console.groq.com/keys> (free, no credit card needed).

3. **Run the server**

   ```bash
   uvicorn app.main:app --reload
   ```

4. **Open** <http://localhost:8000>, upload a PDF, and start asking questions.

> First run downloads a small embedding model (~80 MB) — give it a moment.

## Project structure

| File | What it does |
|------|--------------|
| `app/rag.py` | The RAG brain: extract → chunk → embed → retrieve → answer (via Groq) |
| `app/main.py` | FastAPI server with `/upload`, `/ask`, `/documents` |
| `app/static/index.html` | Simple chat web UI (no build step) |
| `requirements.txt` | Python dependencies |
| `.env` | Your secret API key (never commit this) |

## Things to try next (Phase 2+)

- **Tune chunking** — change `chunk_size` / `overlap` in `app/rag.py` and watch
  answer quality change. This is the #1 lever.
- **Streaming answers** — stream Groq's response token-by-token.
- **Auth + per-user libraries** so each user has their own documents.
- **Evaluation harness** — test answer accuracy on a fixed Q&A set. This is the
  feature that makes the project stand out to recruiters.

## Troubleshooting

- **"No text could be extracted"** — the PDF is probably a scanned image. Phase 1
  only reads text-based PDFs (OCR comes later).
- **401 / auth error** — check your key is pasted correctly in `.env`.
- **Slow first request** — the embedding model is downloading; subsequent runs
  are fast.
