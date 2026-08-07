# MedGraphRAG

**Graph-Augmented Retrieval-Augmented Generation for Oncology Clinical Decision Support**

MedGraphRAG combines hierarchical document retrieval, a medical knowledge
graph, hybrid (dense + sparse) search, cross-encoder reranking, and a local
LLM to answer oncology clinical questions with cited, evidence-grounded
answers drawn from six oncology textbooks — entirely on a laptop with 8GB
of RAM, no cloud APIs, and no GPU.

## Why this design

Every component was chosen under one hard constraint: **run comfortably on
an 8GB Apple Silicon MacBook Air**. That ruled out Neo4j (extra server
process), FAISS (heavier setup than needed at this corpus scale), large
embedding/reranker models, and any cloud/GPU-dependent LLM. Instead:

| Concern | Choice | Why |
|---|---|---|
| Knowledge graph | NetworkX (in-memory) | No server process; plenty for 6 textbooks |
| Vector store | ChromaDB (embedded) | Local DuckDB+Parquet backend, no Docker |
| Embeddings | BAAI/bge-base-en-v1.5 | Strong MTEB retrieval score at only ~440MB |
| Reranker | BAAI/bge-reranker-base | Applied only to top-N candidates, cheap at this scale |
| LLM | Qwen2.5 3B Instruct via Ollama | Weights live in the Ollama daemon, not Python's heap |
| Sparse retrieval | rank-bm25 | Pure Python, no Elasticsearch/Lucene |

## Architecture

```
PDF Textbooks
   │
   ▼
[1] PDF Loading (PyMuPDF) ──▶ [2] Cleaning ──▶ [3] Metadata Extraction
   │
   ▼
[4] Hierarchical Chunking (parent/child windows)
   │
   ├──▶ [5] Medical Entity Extraction (SciSpaCy) ──▶ [6] Relation Extraction
   │           │
   │           ▼
   │      [7] Knowledge Graph (NetworkX)
   │
   ▼
[8] Embedding Generation (BGE-base) ──▶ [9] ChromaDB Indexing

────────────────────── Query Time ──────────────────────

Query ──▶ [10] Hybrid Retrieval (Dense + BM25) ──┐
      └─▶ [11] Graph Retrieval (entity expansion) ┴─▶ Fused candidates
                                                        │
                                                        ▼
                                          [12] Cross-Encoder Reranking
                                                        │
                                                        ▼
                                     [13] Prompt Construction (cited evidence)
                                                        │
                                                        ▼
                                        [14] LLM Generation (Qwen2.5 3B / Ollama)
                                                        │
                                                        ▼
                                        [15] Evidence Grounding Verification
                                                        │
                                                        ▼
                                              Grounded, cited answer
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for full module-by-module detail.

## Project structure

```
MedGraphRAG/
├── configs/            Hydra/OmegaConf YAML configs (paths, model, retrieval)
├── preprocessing/       PDF loading, cleaning, metadata, hierarchical chunking
├── entity_extraction/   SciSpaCy NER + dependency-parse relation extraction
├── graph/                NetworkX knowledge graph construction + retrieval
├── embeddings/           BGE embedder + ChromaDB indexing
├── retrieval/             BM25, dense, and hybrid fusion retrieval
├── reranker/              BGE cross-encoder reranking
├── generator/             Prompt construction, Ollama generation, evidence grounding
├── evaluation/             RAGAS, DeepEval, hallucination analysis, visualization
├── benchmark/              Baseline methods + benchmark/ablation runner
├── prompts/                 System + QA prompt templates
├── app/                      Optional FastAPI query service
├── utils/                     Logging, exceptions, I/O helpers
├── tests/                      pytest unit tests
├── docs/                        Architecture + reproducibility docs
├── notebooks/                    Exploratory analysis (empty by default)
├── outputs/                       Generated artifacts (graph, Chroma DB, figures, logs)
├── main.py                         Pipeline entry point (Hydra-driven)
└── requirements.txt
```

## Setup

### 1. Prerequisites
- macOS on Apple Silicon (or any Python 3.11 environment; heavier textbook
  corpora will simply take longer on non-M-series hardware)
- Python 3.11
- [Ollama](https://ollama.com) installed and running

### 2. Install dependencies
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Pull the local LLM
```bash
ollama pull qwen2.5:3b-instruct
```

### 4. Add your source textbooks
Place the six oncology textbook PDFs in `data/raw/`.

### 5. Configure environment
```bash
cp .env.example .env
```

### 6. Run the ingestion pipeline
```bash
python main.py
```
This runs Stages 1–9: PDF loading → cleaning → metadata extraction →
hierarchical chunking → entity/relation extraction → knowledge graph
construction → embedding generation → ChromaDB indexing. Intermediate
artifacts land in `data/processed/` and `outputs/`.

### 7. Query the system
Either via the FastAPI service:
```bash
uvicorn app.api:app --reload --port 8000
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "What are the cardiac risks of trastuzumab therapy?"}'
```
or directly in Python — see `docs/REPRODUCIBILITY.md` for a full code snippet.

### 8. Run benchmarks / ablations
```bash
python -m benchmark.run_benchmark
```
Produces `outputs/benchmark_results/summary.csv` comparing Vanilla RAG,
BM25, Hybrid Retrieval, GraphRAG, and the full proposed method across
faithfulness, answer relevancy, context precision/recall, and hallucination rate.

### 9. Run tests
```bash
pytest
```
The default suite avoids downloading model weights by using lightweight
fakes for spaCy/embedding/LLM dependencies (see `tests/test_entity_extraction.py`
and `tests/test_retrieval.py`), so it runs fast on any machine.

## Reproducibility & the research paper

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for exact steps to
reproduce every reported result, and [`docs/MedGraphRAG_IEEE_Paper.md`](docs/MedGraphRAG_IEEE_Paper.md)
for the full paper draft (methodology, related work, results, limitations).

## Hardware notes

Every stage is designed to run **sequentially**, not concurrently — the
embedder, reranker, and SciSpaCy models are loaded and used in separate
pipeline stages rather than held in memory simultaneously, except at API
serving time (`app/api.py`), where all models are loaded once at startup;
expect ~3–5GB resident memory for the API service depending on model choice.

## License
MIT — see project metadata in `pyproject.toml`.
