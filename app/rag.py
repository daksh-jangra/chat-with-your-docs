"""
rag.py — the "brain" of the app.

This file does the 4 core steps of RAG (Retrieval-Augmented Generation):
  1. Read a PDF and pull out its text (page by page).
  2. Split that text into small overlapping "chunks".
  3. Turn each chunk into numbers (an "embedding") and store it in a vector DB.
  4. When a question comes in, find the most similar chunks and ask Claude to
     answer using ONLY those chunks — with citations.

The embeddings run locally and for free (Chroma's built-in model), so the only
thing you need an API key for is the final answer step (Claude).
"""

import io
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader

# Load GROQ_API_KEY (and friends) from the .env file in the project root.
load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# Where Chroma stores the vector database on disk. It's created automatically.
_DB_DIR = Path(__file__).resolve().parent.parent / "chroma_db"

# One Chroma client + collection for the whole app.
# The collection uses Chroma's DEFAULT embedding function (a small model called
# all-MiniLM-L6-v2) which runs on your machine — no embedding API key needed.
_client = chromadb.PersistentClient(path=str(_DB_DIR))
_collection = _client.get_or_create_collection(name="documents")

# One Groq client for the whole app. It reads GROQ_API_KEY from the env.
_llm = Groq()


# ---------------------------------------------------------------------------
# Step 1 — read the PDF, one page at a time (so we can cite page numbers later)
# ---------------------------------------------------------------------------
def extract_pages(file_bytes: bytes) -> list[tuple[int, str]]:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append((i + 1, text))  # 1-based page numbers
    return pages


# ---------------------------------------------------------------------------
# Step 2 — split text into overlapping chunks
# ---------------------------------------------------------------------------
# Why overlap? So a sentence that lands on a chunk boundary isn't cut in half
# and lost. ~1000 chars (~250 words) is a good starting point. Tuning these two
# numbers is the single biggest lever on answer quality — experiment with them!
def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap  # step forward, leaving an overlap
    return chunks


# ---------------------------------------------------------------------------
# Step 3 — ingest: PDF -> pages -> chunks -> embeddings -> vector DB
# ---------------------------------------------------------------------------
def ingest_pdf(file_bytes: bytes, filename: str) -> int:
    pages = extract_pages(file_bytes)

    ids, documents, metadatas = [], [], []
    for page_num, page_text in pages:
        for j, chunk in enumerate(chunk_text(page_text)):
            # A stable, unique id so re-uploading the same file just updates it.
            ids.append(f"{filename}::p{page_num}::c{j}")
            documents.append(chunk)
            metadatas.append({"source": filename, "page": page_num})

    if documents:
        # upsert = insert or overwrite. Embeddings are computed automatically here.
        _collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    return len(documents)


# ---------------------------------------------------------------------------
# Step 4 — ask: find similar chunks, then have Claude answer from them
# ---------------------------------------------------------------------------
def ask(question: str, k: int = 4) -> dict:
    # Embed the question and pull the k most similar chunks out of the DB.
    results = _collection.query(query_texts=[question], n_results=k)

    chunks = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []

    if not chunks:
        return {
            "answer": "No documents have been uploaded yet. Upload a PDF first, "
            "then ask a question.",
            "sources": [],
        }

    # Build a labelled context block so Claude can cite each piece.
    context_blocks = []
    sources = []
    for i, (chunk, meta) in enumerate(zip(chunks, metas), start=1):
        label = f"Source {i} — {meta['source']} (page {meta['page']})"
        context_blocks.append(f"[{label}]\n{chunk}")
        sources.append({"label": label, "text": chunk})
    context = "\n\n".join(context_blocks)

    system_prompt = (
        "You are a helpful assistant that answers questions using ONLY the "
        "document excerpts provided by the user.\n"
        "Rules:\n"
        '- If the answer is not contained in the excerpts, say: "I couldn\'t find '
        'that in the documents." Do not use outside knowledge.\n'
        "- Keep the answer concise and accurate.\n"
        "- Cite the sources you used inline, like [Source 1] or [Source 2]."
    )
    user_prompt = f"Document excerpts:\n{context}\n\nQuestion: {question}"

    completion = _llm.chat.completions.create(
        model=MODEL,
        max_tokens=1024,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    answer = completion.choices[0].message.content

    return {"answer": answer, "sources": sources}


def list_documents() -> list[str]:
    """Return the distinct filenames currently in the vector DB."""
    data = _collection.get(include=["metadatas"])
    names = {m["source"] for m in data.get("metadatas", []) if m}
    return sorted(names)
