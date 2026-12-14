# aditya_generative_ai: Strictly Grounded RAG over the Arthashastra & Gita Compendium

A Retrieval-Augmented Generation (RAG) system that answers questions **only** from the PDF *Compendium of Classical Statecraft & Philosophy: Arthashastra & Gita Selections* (50 pages). Every answer comes with its source chunk ID, which includes the page number. When the PDF does not contain the answer, the system returns exactly `[not found]`.

**Author:** Aditya Mukesh

---

## 1. RAG architecture and workflow

```
                 ┌─────────────────────── INDEXING (runs once) ───────────────────────┐
  PDF (50 pages) │ 1. Ingest (pypdf)  →  2. Clean (drop header/footer lines)          │
                 │ 3. Chunk (900 chars, 150 overlap, sentence-aware, page kept)       │
                 │ 4. Embed (all-MiniLM-L6-v2, 384-dim)  →  5. Store in ChromaDB       │
                 │    PersistentClient → ./chroma_db (reloaded on later runs)         │
                 └────────────────────────────────────────────────────────────────────┘
                 ┌──────────────────────── QUERY: answer(question) ───────────────────┐
  question  ───► │ 6. Embed question → ChromaDB cosine search → top-4 chunks           │
                 │ 7. Grounding gate: best similarity < 0.35  →  "[not found]"         │
                 │ 8. Answer ONLY from the retrieved chunks                            │
                 │    - LLM mode (GROQ_API_KEY set): strict prompt, JSON output,       │
                 │      may only cite retrieved chunk IDs, else "[not found]"          │
                 │    - Extractive mode (no key): the answer is the retrieved text     │
                 │ 9. Return {"answer": ..., "sources": ["page-N-chunk-M", ...]}       │
                 └────────────────────────────────────────────────────────────────────┘
```

| File | Role |
|---|---|
| `config.py` | All settings (chunk size, overlap, top-k, threshold). Loads secrets from `.env` |
| `ingest.py` | PDF ingestion, cleaning, chunking, embedding, and ChromaDB persistence |
| `rag.py` | Retrieval, grounding gate, answer generation, and the required `answer()` function |
| `main.py` | Runs the five assessment questions, prints them, and saves `outputs.json` |
| `chroma_db/` | The persisted vector database, committed so the project runs without re-embedding |

## 2. Implementation details

### PDF ingestion
`ingest.load_pages()` reads every page with **pypdf** and keeps the page number for citations. The running header ("Compendium of ... Official Reference Corpus", "Document Page N of 50"), the footer ("Page N of 50 | Confidential ...") and the `====` rule lines repeat on every page and carry no meaning, so they are removed with regular expressions. Whitespace is then normalised.

### Text chunking
`ingest.split_text()` uses a sliding window of **900 characters with a 150-character overlap**:
- Each chunk tries to end at a real sentence end (`word. ` or `) `). A regex makes sure it never cuts after a list number such as `7. `. An earlier version cut the Saptanga list between "7." and "Mitra", which is why this rule was added.
- The overlap means a sentence near a boundary appears whole in at least one chunk.
- Chunks never cross pages, so every chunk has exactly one page. IDs look like `page-8-chunk-0`.

Result: **50 pages → 99 chunks.** Each content section (Saptanga list, envoys, Sthitaprajna verse) fits whole in a single chunk.

### Embedding generation
ChromaDB's `DefaultEmbeddingFunction`: **all-MiniLM-L6-v2** (sentence-transformers model, ONNX runtime, 384 dimensions). It runs locally, so embedding needs no API key.

### ChromaDB implementation and persistence
- `chromadb.PersistentClient(path="chroma_db")`, collection `arthashastra_gita`, `hnsw:space = cosine`.
- Each record stores the chunk text, its ID (`page-N-chunk-M`) and the metadata `{"page": N}`.
- `build_index()` checks `collection.count()`. If vectors already exist, it **reloads them and makes no new embeddings** (the output shows `Loaded existing ChromaDB ... No new embeddings made.`). To rebuild, run `python ingest.py --rebuild`.

### Strict grounding and `[not found]`
Two gates stop the system from using outside knowledge:
1. **Similarity gate:** if the closest chunk's cosine similarity is below **0.35**, the answer is `[not found]`. In-document questions score about 0.67-0.69; out-of-document questions score below 0.30 (see the table below).
2. **Answer gate:**
   - *LLM mode* (when `GROQ_API_KEY` is set): the prompt allows only the retrieved context, forbids outside knowledge, and requires JSON `{"answer", "sources"}`. Sources that were not retrieved are dropped. Any answer without a valid source becomes `[not found]`.
   - *Extractive mode* (default, no key): the answer is the retrieved section text itself, with the boilerplate compliance note removed. Nothing can be invented.

### Required function
```python
from rag import answer

answer("What are the seven limbs of the state?")
# {"answer": "... 1. Swamin ... 7. Mitra (The Steadfast Foreign Ally)", "sources": ["page-8-chunk-0"]}
```

### Environment variables
Secrets are never hardcoded. Copy `.env.example` to `.env` and, optionally, set `GROQ_API_KEY` (and `GROQ_MODEL`). `.env` is in `.gitignore`.

## 3. How to run

```bash
# put the assigned PDF at data/arthashastra_and_gita_compendium_50p.pdf
# (it is not committed because its footer says "Do Not Distribute")
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # optional: add GROQ_API_KEY for LLM mode
python ingest.py              # builds chroma_db (skipped if it already exists)
python main.py                # answers Q1-Q5 and writes outputs.json
```

## 4. Assessment questions, generated answers and sources

Generated by `python main.py` (extractive mode). The full output is in [`outputs.json`](outputs.json).

| # | Question | Generated answer | Sources | Top similarity |
|---|---|---|---|---|
| Q1 | According to the Saptanga theory section of the provided text, what are the seven constituent limbs (Prakritis) of a sovereign state? | A sovereign state is constituted by seven interdependent organic limbs (Prakritis): 1. Swamin (The Sovereign Ruler or King) 2. Amatya (The Council of Ministers and High Officials) 3. Janapada (The Territory and its Settled Population) 4. Durga (The Fortified Capital and Defensive Strongholds) 5. Kosha (The Royal Treasury and Financial Reserves) 6. Danda or Bala (The Standing Army and Coercive Authority) 7. Mitra (The Steadfast Foreign Ally) | `page-8-chunk-0` (page 8) | 0.672 |
| Q2 | In which year was the Battle of Plassey fought between the British East India Company and the Nawab of Bengal? | `[not found]` | none | 0.193 |
| Q3 | How many categories of envoys (Dutas) are identified in the text according to their level of authority, and what are their designations? | Envoys (Dutas) are classified into exactly three distinct categories based on their level of authority: 1. Nisrishtarthah: A Plenipotentiary Ambassador endowed with full ministerial qualifications and discretionary authority to negotiate treaties. 2. Parimitarthah: An Envoy Extraordinary entrusted with a strictly limited, predefined mission. 3. Shasanaharah: A Royal Messenger or Bearer of Dispatches authorized only to deliver written decrees. | `page-19-chunk-0` (page 19) | 0.693 |
| Q4 | What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects? | In Chapter 2 of the philosophical dialogue, the sage of steady wisdom (Sthitaprajna) who completely withdraws their senses from external sense objects is explicitly compared to a tortoise (kurma) drawing its head and limbs entirely inside its protective shell. | `page-36-chunk-0` (page 36) | 0.666 |
| Q5 | Which political coalition won the 2024 Indian General Election? | `[not found]` | none | 0.289 |

## 5. Expected vs actual answers

| # | Expected answer | Actual generated answer | Source | Result |
|---|---|---|---|---|
| Q1 | Swamin, Amatya, Janapada, Durga, Kosha, Danda/Bala, Mitra (page 8) | All seven limbs, with descriptions | page-8-chunk-0 | ✅ Correct |
| Q2 | `[not found]`: the PDF does not mention Plassey (1757 is outside knowledge and must not be used) | `[not found]` | none | ✅ Correct |
| Q3 | Three: Nisrishtarthah, Parimitarthah, Shasanaharah (page 19) | Three, with all three designations and their roles | page-19-chunk-0 | ✅ Correct |
| Q4 | A tortoise (kurma) withdrawing its head and limbs into its shell (page 36) | Tortoise (kurma) drawing its head and limbs inside its shell | page-36-chunk-0 | ✅ Correct |
| Q5 | `[not found]`: the 2024 election is not in the PDF | `[not found]` | none | ✅ Correct |

**Score: 5 / 5.** The three answerable questions cite the correct page. The two outside-knowledge questions are refused, even though the answers are widely known.

## 6. Screenshot of the execution output

![Execution output of python main.py](screenshots/run_output.png)

The second line shows that ChromaDB was reloaded from disk without generating new embeddings. The full text is in [`run_output.txt`](run_output.txt).
