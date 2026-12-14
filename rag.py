"""Steps 5-8: retrieve chunks from ChromaDB and answer only from them, with sources, or return [not found]."""

import json
import re

from config import GROQ_API_KEY, GROQ_MODEL, MIN_SIMILARITY, NOT_FOUND, TOP_K
from ingest import build_index

_collection = None

# Boilerplate sentence that ends every content page; it is never part of an answer.
COMPLIANCE = re.compile(r"\s*Operational Compliance Note.*$", re.S)


def collection():
    global _collection
    if _collection is None:
        _collection = build_index()
    return _collection


def retrieve(question, k=TOP_K):
    """Returns the k closest chunks with their cosine similarity (1 = same meaning)."""
    found = collection().query(query_texts=[question], n_results=k)
    return [
        {"id": id, "page": meta["page"], "text": doc, "similarity": round(1 - dist, 3)}
        for id, doc, meta, dist in zip(found["ids"][0], found["documents"][0], found["metadatas"][0], found["distances"][0])
    ]


PROMPT = """You answer questions using ONLY the context below, taken from one PDF.
Rules:
- Use no outside knowledge at all, even if you know the answer.
- If the context does not contain the answer, reply with answer exactly "[not found]" and sources [].
- Otherwise answer clearly and completely, and list the chunk ids you used.
Reply as JSON: {{"answer": "...", "sources": ["page-N-chunk-M", ...]}}

Context:
{context}

Question: {question}"""


def llm_answer(question, chunks):
    from groq import Groq

    context = "\n\n".join(f"[{c['id']}]\n{COMPLIANCE.sub('', c['text'])}" for c in chunks)
    reply = Groq(api_key=GROQ_API_KEY).chat.completions.create(
        model=GROQ_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": PROMPT.format(context=context, question=question)}],
    )
    data = json.loads(reply.choices[0].message.content)
    allowed = {c["id"] for c in chunks}
    sources = [s for s in data.get("sources", []) if s in allowed]  # never cite a chunk that was not retrieved
    text = str(data.get("answer", "")).strip()
    if not text or NOT_FOUND in text or not sources:
        return {"answer": NOT_FOUND, "sources": []}
    return {"answer": text, "sources": sources}


def extractive_answer(chunks):
    """No LLM: the answer is the retrieved text itself, so nothing can be invented."""
    best = chunks[0]
    text = COMPLIANCE.sub("", best["text"]).strip()
    # Drop the module heading before the actual section, e.g. "CHAPTER 1 | MODULE 8.0: ... BOOK VI, ..."
    text = re.sub(r"^CHAPTER \d+ \| MODULE [\d.]+: [A-Z ,()&-]+?(?=(BOOK|PART|SECTION) )", "", text).strip()
    return {"answer": text, "sources": [best["id"]]}


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    chunks = retrieve(question)
    # Gate 1: if nothing in the PDF is close to the question, do not answer.
    if not chunks or chunks[0]["similarity"] < MIN_SIMILARITY:
        return {"answer": NOT_FOUND, "sources": []}
    # Gate 2: the LLM (when a key is set) must answer from the chunks or say [not found].
    if GROQ_API_KEY:
        return llm_answer(question, chunks)
    return extractive_answer(chunks)
