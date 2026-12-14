"""Steps 1-4: read the PDF, clean it, split it into overlapping chunks, embed them and store them in ChromaDB."""

import re

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from pypdf import PdfReader

from config import CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION, DB_DIR, PDF_PATH

# Lines repeated on every page that carry no meaning: the running header and the footer.
NOISE = [
    re.compile(r"^Compendium of Classical Statecraft .* Official Reference Corpus$"),
    re.compile(r"^Document Page \d+ of \d+$"),
    re.compile(r"^Page \d+ of \d+ \| Confidential Assessment Corpus.*$"),
    re.compile(r"^=+$"),
]


SENTENCE_END = re.compile(r"(?<=[a-z\)])[.:] ")


def load_pages(path=PDF_PATH):
    """Step 1, ingestion: one entry per page, with the page number kept for citations."""
    pages = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        lines = [line.strip() for line in (page.extract_text() or "").splitlines()]
        kept = [line for line in lines if line and not any(p.match(line) for p in NOISE)]
        text = re.sub(r"\s+", " ", " ".join(kept)).strip()
        if text:
            pages.append({"page": number, "text": text})
    return pages


def split_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Step 2, chunking: windows of about `size` characters that end on a sentence or word boundary.
    Each window starts `overlap` characters before the previous one ended, so no idea is cut in half."""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Prefer to end after a full stop, otherwise after a space.
            # A sentence ends with "word. " or ") ", never with a list number like "7. ".
            cuts = [m.end() for m in SENTENCE_END.finditer(text, start, end)]
            cut = cuts[-1] if cuts else -1
            end = cut if cut > start + size // 2 else max(text.rfind(" ", start, end), start + 1)
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        next_start = max(end - overlap, start + 1)
        # Start the next window at a word boundary.
        space = text.find(" ", next_start)
        start = space + 1 if 0 <= space < end else next_start
    return [c for c in chunks if c]


def make_chunks(pages):
    chunks = []
    for page in pages:
        for i, text in enumerate(split_text(page["text"])):
            chunks.append({"id": f"page-{page['page']}-chunk-{i}", "page": page["page"], "text": text})
    return chunks


def get_collection():
    """Step 3-4: ChromaDB with all-MiniLM-L6-v2 embeddings (ONNX, runs locally, no API key).
    PersistentClient writes to disk, so a second run reloads the vectors instead of embedding again."""
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_or_create_collection(
        COLLECTION,
        embedding_function=DefaultEmbeddingFunction(),
        metadata={"hnsw:space": "cosine"},
    )


def build_index(force=False):
    collection = get_collection()
    if collection.count() > 0 and not force:
        print(f"Loaded existing ChromaDB from '{DB_DIR}' ({collection.count()} chunks). No new embeddings made.")
        return collection

    if force and collection.count() > 0:
        collection.delete(ids=collection.get()["ids"])

    pages = load_pages()
    chunks = make_chunks(pages)
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[{"page": c["page"]} for c in chunks],
    )
    print(f"Ingested {len(pages)} pages into {len(chunks)} chunks and saved them to '{DB_DIR}'.")
    return collection


if __name__ == "__main__":
    import sys

    build_index(force="--rebuild" in sys.argv)
