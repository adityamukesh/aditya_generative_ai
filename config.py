"""All settings in one place. Secrets come from the environment or a .env file, never from code."""

import os

from dotenv import load_dotenv

load_dotenv()  # reads .env if it exists

PDF_PATH = "data/arthashastra_and_gita_compendium_50p.pdf"

# ChromaDB is stored on disk here, so embeddings are made only once.
DB_DIR = "chroma_db"
COLLECTION = "arthashastra_gita"

# Chunking: about 900 characters per chunk, with 150 characters shared between neighbours.
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150

# Retrieval
TOP_K = 4
# If even the closest chunk is less similar than this (cosine, 0 to 1), the answer is not in the PDF.
MIN_SIMILARITY = 0.35

NOT_FOUND = "[not found]"

# Optional LLM. If GROQ_API_KEY is not set, the project still works in extractive mode.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
