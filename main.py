"""
FastAPI server (the REST API).

Run:   uvicorn main:app --reload
Docs:  http://127.0.0.1:8000/docs   (a ready-made UI where you can try /ask)
"""
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import rag
from config import LLM_MODEL, LOG_FILE


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        rag.warmup()
        print("Embedding model and ChromaDB ready.")
    except rag.IndexNotReady as exc:
        print(f"WARNING: {exc}")
    yield


app = FastAPI(title="College Notice Helpdesk",
              description="Ask questions about the college handbook, syllabus and notices (RAG).",
              lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3,
                          examples=["What is the minimum attendance required?"])


class Source(BaseModel):
    source: str
    page: int


class AskResponse(BaseModel):
    answered: bool
    answer: str
    sources: list[Source]
    best_distance: float | None


@app.get("/health")
def health():
    return {"status": "ok", "llm_model": LLM_MODEL}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        return rag.answer(req.question.strip())
    except (rag.IndexNotReady, rag.LLMUnavailable) as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/unanswered")
def unanswered():
    """Admin view: questions the bot could not answer (newest first)."""
    if not LOG_FILE.exists():
        return {"count": 0, "items": []}
    df = pd.read_csv(LOG_FILE).fillna("")
    df = df.sort_values("timestamp", ascending=False)
    return {"count": len(df), "items": df.to_dict(orient="records")}
