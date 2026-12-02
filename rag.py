"""
Core logic. A question comes in -> find the most relevant chunks -> if the match is weak,
say "not found" and log the question -> otherwise give the chunks to the LLM (Ollama)
and return the answer together with its sources.
"""
import csv
from datetime import datetime

import ollama

from config import DISTANCE_THRESHOLD, LLM_MODEL, LOG_FILE, TOP_K
from common import embed_query, get_collection, get_embedder

NOT_FOUND_MSG = ("I couldn't find this in the college documents. "
                 "Your question has been logged for the admin to review.")

SYSTEM_PROMPT = """You are a helpful assistant for college students.
Answer the question using ONLY the context provided below.

Rules:
- If the context does not contain the answer, reply with exactly: NOT_FOUND
- Never use outside knowledge and never guess.
- Reply in 1-3 clear, natural sentences, like a helpful senior explaining it to a student.
- Use a short list only when the answer is a long list of items (for example, a list of subjects).
- Do not mention "the context" or "the document" in your reply.
- If the student writes in Hinglish, reply in simple Hinglish. Otherwise reply in English."""

class IndexNotReady(Exception):
    """ChromaDB has no data yet (ingest.py has not been run)."""


class LLMUnavailable(Exception):
    """Ollama is not running, or the model has not been pulled."""


_collection = None


def _collection_or_fail():
    global _collection
    if _collection is None:
        try:
            _collection = get_collection()
        except Exception as exc:
            raise IndexNotReady("No documents indexed yet. Run `python ingest.py` first.") from exc
    return _collection


def warmup():
    """Load the model and the database at server start, so the first question is not slow."""
    get_embedder()
    _collection_or_fail()


def retrieve(question: str, k: int = TOP_K):
    """Embed the question and fetch the k most similar chunks from ChromaDB."""
    result = _collection_or_fail().query(query_embeddings=embed_query(question), n_results=k)
    hits = []
    for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0],
                               result["distances"][0]):
        hits.append({"text": doc, "source": meta["source"], "page": meta["page"],
                     "distance": dist})
    return hits  # best match (smallest distance) first


def log_unanswered(question: str, reason: str, best_distance):
    """Save a question we could not answer to a CSV file (for the admin and for analysis)."""
    is_new = not LOG_FILE.exists()
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["timestamp", "question", "reason", "best_distance"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"), question, reason,
                         "" if best_distance is None else round(best_distance, 3)])


def _not_answered(question, reason, best):
    log_unanswered(question, reason, best)
    return {"answered": False, "answer": NOT_FOUND_MSG, "sources": [],
            "best_distance": None if best is None else round(best, 3)}


def answer(question: str):
    hits = retrieve(question)
    best = hits[0]["distance"] if hits else None

    # Guard 1: even the best chunk is not similar enough -> do not call the LLM at all
    if not hits or best > DISTANCE_THRESHOLD:
        return _not_answered(question, "low_similarity", best)

    good = [h for h in hits if h["distance"] <= DISTANCE_THRESHOLD]
    context = "\n\n---\n\n".join(
        f"[Source: {h['source']}, page {h['page']}]\n{h['text']}" for h in good)

    try:
        response = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
            options={"temperature": 0},  # 0 = same question gives the same answer, less guessing
        )
    except Exception as exc:
        raise LLMUnavailable(
            f"Could not reach Ollama model '{LLM_MODEL}'. Is Ollama running and the model "
            f"pulled? ({exc})") from exc

    text = response["message"]["content"].strip()

    # Guard 2: chunks were found, but they do not contain the answer and the LLM said so
    if "NOT_FOUND" in text:
        return _not_answered(question, "llm_said_not_found", best)

    sources, seen = [], set()
    for h in good:
        key = (h["source"], h["page"])
        if key not in seen:
            seen.add(key)
            sources.append({"source": h["source"], "page": h["page"]})
    return {"answered": True, "answer": text, "sources": sources,
            "best_distance": round(best, 3)}
