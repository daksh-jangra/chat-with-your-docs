"""
main.py — the web server.

It exposes 3 things:
  GET  /          -> the chat web page (app/static/index.html)
  POST /upload    -> upload a PDF, which gets ingested into the vector DB
  POST /ask       -> ask a question, get an answer + the sources it used

Run it from the project root with:
    uvicorn app.main:app --reload
Then open http://localhost:8000
"""

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import rag

app = FastAPI(title="Chat with your docs")

_STATIC = Path(__file__).resolve().parent / "static"


@app.get("/")
def home():
    return FileResponse(_STATIC / "index.html")


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")
    data = await file.read()
    try:
        n_chunks = rag.ingest_pdf(data, file.filename)
    except Exception as exc:  # noqa: BLE001 — keep it simple for a learning project
        raise HTTPException(status_code=500, detail=f"Could not read PDF: {exc}")
    if n_chunks == 0:
        raise HTTPException(
            status_code=400,
            detail="No text could be extracted (is this a scanned/image-only PDF?).",
        )
    return {"filename": file.filename, "chunks": n_chunks}


class Question(BaseModel):
    question: str


@app.post("/ask")
def ask(payload: Question):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    return rag.ask(payload.question)


@app.get("/documents")
def documents():
    return {"documents": rag.list_documents()}
