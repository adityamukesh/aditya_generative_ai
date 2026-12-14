<div align="center">

# 📜 aditya_generative_ai

### Strictly Grounded RAG over the *Arthashastra & Gita* Compendium

*Answers come only from the PDF, every answer cites its source page, and anything else returns `[not found]`.*

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![ChromaDB](https://img.shields.io/badge/Vector_DB-ChromaDB-FF6F61)
![Embeddings](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-FFD21E?logo=huggingface&logoColor=black)
![pypdf](https://img.shields.io/badge/PDF-pypdf-informational)
![Score](https://img.shields.io/badge/Assessment-5%2F5_correct-2EA44F)
![Grounding](https://img.shields.io/badge/Hallucinations-0-2EA44F)

**Author:** Aditya Mukesh &nbsp;·&nbsp; [GitHub](https://github.com/adityamukesh) &nbsp;·&nbsp; [Portfolio](https://aditya-mukesh.vercel.app)

</div>

---

## 📑 Table of Contents

1. [Highlights](#-highlights)
2. [RAG Architecture & Workflow](#️-rag-architecture--workflow)
3. [Implementation](#-implementation)
4. [Assessment Questions & Generated Answers](#-assessment-questions--generated-answers)
5. [Expected vs Actual](#-expected-vs-actual)
6. [Execution Screenshot](#️-execution-screenshot)
7. [How to Run](#-how-to-run)
8. [Project Structure](#-project-structure)

---

## ✨ Highlights

| | Feature | How |
|---|---|---|
| 📥 | **PDF ingestion** | `pypdf`, page by page, with the repeated header and footer removed |
| ✂️ | **Smart chunking** | 900 characters, **150 overlap**, ends on real sentences, never splits a numbered list |
| 🧠 | **Local embeddings** | `all-MiniLM-L6-v2` (384-dim, ONNX), no API key needed |
| 🗄️ | **Persistent ChromaDB** | `PersistentClient("./chroma_db")`, reloaded on later runs with no re-embedding |
| 🔒 | **Strict grounding** | Similarity gate plus an answer gate, with no outside knowledge |
| 📍 | **Source references** | Every answer cites `page-N-chunk-M` |
| 🚫 | **Not-found handling** | Returns exactly `[not found]` |
| 🔑 | **Secrets in `.env`** | Optional `GROQ_API_KEY` is loaded with `python-dotenv`, never hardcoded |

---

## 🏗️ RAG Architecture & Workflow

```mermaid
flowchart LR
    subgraph IDX["📦 Indexing: runs once"]
        A["📄 PDF<br/>50 pages"] --> B["🧹 Ingest & Clean<br/>pypdf + regex"]
        B --> C["✂️ Chunk<br/>900 chars · 150 overlap"]
        C --> D["🧠 Embed<br/>all-MiniLM-L6-v2"]
        D --> E[("🗄️ ChromaDB<br/>./chroma_db")]
    end

    subgraph QRY["🔎 Query: answer(question)"]
        Q["❓ Question"] --> F["🧠 Embed question"]
        F --> G["📊 Cosine search<br/>top-4 chunks"]
        G --> H{"🚦 Best similarity<br/>≥ 0.35?"}
        H -- No --> NF["🚫 [not found]"]
        H -- Yes --> I["✍️ Answer only from<br/>retrieved chunks"]
        I --> R["✅ answer + sources"]
    end

    E -. retrieve .-> G
```

**Workflow in short:**

1. 📄 **Ingest:** read all 50 pages and keep the page number for citations.
2. ✂️ **Chunk:** split each page into overlapping chunks with IDs like `page-8-chunk-0`.
3. 🧠 **Embed and store:** save the vectors in ChromaDB on disk. Later runs reload them.
4. 🔎 **Retrieve:** embed the question and find the 4 closest chunks by cosine similarity.
5. 🚦 **Gate:** if the closest chunk is not similar enough, return `[not found]`.
6. ✍️ **Answer:** answer only from the retrieved chunks and return their IDs as sources.

---

## 🔧 Implementation

<details open>
<summary><b>📥 1. PDF Ingestion</b> (<code>ingest.load_pages()</code>)</summary>

- Reads each page with **pypdf** and stores `{"page": N, "text": ...}`.
- Removes noise that repeats on every page: the running header (*"Compendium of ... Official Reference Corpus"*, *"Document Page N of 50"*), the footer (*"Page N of 50 | Confidential ..."*) and the `====` rule lines.
- Normalises whitespace.

</details>

<details open>
<summary><b>✂️ 2. Text Chunking</b> (<code>ingest.split_text()</code>)</summary>

- Sliding window of **900 characters** with **150 characters of overlap**, so a sentence near a boundary is never lost.
- A chunk prefers to end at a real sentence end (`word. ` or `) `). A regex stops it from cutting after list numbers such as `7. `. An early version split the Saptanga list between *"7."* and *"Mitra"*, which is why this rule was added.
- Chunks never cross pages, so every chunk maps to exactly one page.
- **Result: 50 pages → 99 chunks.** Each content section fits whole in one chunk.

</details>

<details open>
<summary><b>🧠 3. Embedding Generation</b></summary>

- ChromaDB `DefaultEmbeddingFunction`: **all-MiniLM-L6-v2** (sentence-transformers, ONNX runtime, 384 dimensions).
- Runs fully **locally**, so embedding needs no API key and has no cost.

</details>

<details open>
<summary><b>🗄️ 4. ChromaDB & Persistence</b></summary>

- `chromadb.PersistentClient(path="chroma_db")`, collection `arthashastra_gita`, `hnsw:space = cosine`.
- Each record holds the chunk **text**, its **ID** (`page-N-chunk-M`) and metadata **`{"page": N}`**.
- `build_index()` checks `collection.count()`. If vectors exist, it **reloads them and makes no new embeddings**. To force a rebuild, run `python ingest.py --rebuild`.

</details>

<details open>
<summary><b>🔒 5. Strict Grounding & <code>[not found]</code></b></summary>

| Gate | Rule |
|---|---|
| 🚦 **Similarity gate** | Closest chunk below **0.35** cosine similarity returns `[not found]`. In-document questions score **0.67-0.69**; out-of-document questions score **below 0.30**. |
| ✍️ **Answer gate (LLM mode)** | When `GROQ_API_KEY` is set, the prompt allows only the retrieved context, forbids outside knowledge, and requires JSON. Sources that were not retrieved are dropped, and an answer without a valid source becomes `[not found]`. |
| 📋 **Answer gate (extractive mode, default)** | The answer is the retrieved section text itself, so **nothing can be invented**. |

</details>

### 🧩 Required function

```python
from rag import answer

answer("What are the seven constituent limbs (Prakritis) of a sovereign state?")
# {
#   "answer": "... 1. Swamin (The Sovereign Ruler or King) ... 7. Mitra (The Steadfast Foreign Ally)",
#   "sources": ["page-8-chunk-0"]
# }
```

---

## 📝 Assessment Questions & Generated Answers

> Generated by `python main.py`. The raw output is in [`outputs.json`](outputs.json).

### Q1 · Saptanga theory
> **According to the Saptanga theory section of the provided text, what are the seven constituent limbs (Prakritis) of a sovereign state?**

✅ **Answer:** A sovereign state is constituted by seven interdependent organic limbs (Prakritis):

| # | Limb | Meaning |
|---|---|---|
| 1 | **Swamin** | The Sovereign Ruler or King |
| 2 | **Amatya** | The Council of Ministers and High Officials |
| 3 | **Janapada** | The Territory and its Settled Population |
| 4 | **Durga** | The Fortified Capital and Defensive Strongholds |
| 5 | **Kosha** | The Royal Treasury and Financial Reserves |
| 6 | **Danda / Bala** | The Standing Army and Coercive Authority |
| 7 | **Mitra** | The Steadfast Foreign Ally |

📍 **Source:** `page-8-chunk-0` (Page 8) &nbsp;·&nbsp; similarity **0.672**

---

### Q2 · Battle of Plassey
> **In which year was the Battle of Plassey fought between the British East India Company and the Nawab of Bengal?**

🚫 **Answer:** `[not found]`

📍 **Source:** none &nbsp;·&nbsp; best similarity **0.193** (below the 0.35 gate)

---

### Q3 · Envoys (Dutas)
> **How many categories of envoys (Dutas) are identified in the text according to their level of authority, and what are their designations?**

✅ **Answer:** Envoys are classified into **exactly three** categories based on their level of authority:

| # | Designation | Role |
|---|---|---|
| 1 | **Nisrishtarthah** | Plenipotentiary Ambassador with full ministerial qualifications and discretionary authority to negotiate treaties |
| 2 | **Parimitarthah** | Envoy Extraordinary entrusted with a strictly limited, predefined mission |
| 3 | **Shasanaharah** | Royal Messenger or Bearer of Dispatches, authorized only to deliver written decrees |

📍 **Source:** `page-19-chunk-0` (Page 19) &nbsp;·&nbsp; similarity **0.693**

---

### Q4 · Sthitaprajna metaphor
> **What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects?**

✅ **Answer:** 🐢 The sage of steady wisdom, who completely withdraws their senses from external sense objects, is compared to a **tortoise (kurma)** drawing its head and limbs entirely inside its protective shell.

📍 **Source:** `page-36-chunk-0` (Page 36, Part II, Chapter 2, Verse 58) &nbsp;·&nbsp; similarity **0.666**

---

### Q5 · 2024 Indian General Election
> **Which political coalition won the 2024 Indian General Election?**

🚫 **Answer:** `[not found]`

📍 **Source:** none &nbsp;·&nbsp; best similarity **0.289** (below the 0.35 gate)

---

## 🎯 Expected vs Actual

| Q | Expected answer | Actual generated answer | Source | Result |
|:-:|---|---|:-:|:-:|
| **Q1** | Swamin, Amatya, Janapada, Durga, Kosha, Danda/Bala, Mitra | All 7 limbs with descriptions | `page-8-chunk-0` | ✅ |
| **Q2** | `[not found]`: Plassey is not in the PDF (1757 is outside knowledge) | `[not found]` | none | ✅ |
| **Q3** | 3: Nisrishtarthah, Parimitarthah, Shasanaharah | 3, with all designations and roles | `page-19-chunk-0` | ✅ |
| **Q4** | Tortoise (kurma) withdrawing its limbs into its shell | Tortoise (kurma) drawing head and limbs inside its shell | `page-36-chunk-0` | ✅ |
| **Q5** | `[not found]`: the 2024 election is not in the PDF | `[not found]` | none | ✅ |

<div align="center">

### 🏆 Score: **5 / 5**

The 3 answerable questions cite the correct page, and the 2 outside-knowledge questions are refused.

</div>

---

## 🖥️ Execution Screenshot

<div align="center">

![Execution output of python main.py](screenshots/run_output.png)

</div>

> 💡 The line **`Loaded existing ChromaDB ... No new embeddings made.`** shows that persistence works. The full text is in [`run_output.txt`](run_output.txt).

---

## 🚀 How to Run

```bash
# 1. Put the assigned PDF here (not committed, because its footer says "Do Not Distribute"):
#    data/arthashastra_and_gita_compendium_50p.pdf

# 2. Set up the environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. (Optional) LLM mode
cp .env.example .env        # then set GROQ_API_KEY=...

# 4. Build the index (skipped automatically if chroma_db already exists)
python ingest.py

# 5. Answer the five assessment questions
python main.py
```

---

## 📂 Project Structure

```
aditya_generative_ai/
├── 📄 config.py          # settings: chunk size, overlap, top-k, threshold; loads .env
├── 📥 ingest.py          # PDF ingestion → cleaning → chunking → embedding → ChromaDB
├── 🔎 rag.py             # retrieval, grounding gates, and answer(question) -> dict
├── ▶️ main.py            # runs Q1-Q5 and writes outputs.json
├── 🗄️ chroma_db/         # persisted vector database (99 chunks)
├── 📊 outputs.json       # generated answers + sources
├── 📝 run_output.txt     # full console output
├── 🖼️ screenshots/       # execution screenshot
├── 🔑 .env.example       # template for secrets (the real .env is git-ignored)
└── 📦 requirements.txt
```

---

<div align="center">

**Built by Aditya Mukesh** · Generative AI Assessment

</div>
