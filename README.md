# FindDoc Assistant

Production-style RAG backend for finance PDFs: upload a PDF, ask questions in
natural language, get streamed answers with page-level citations — and an honest
"I don't know" when the documents don't contain the answer.

## Architecture

```mermaid
flowchart LR
    Client -->|POST /ingest PDF| API[FastAPI API layer]
    Client -->|POST /ask SSE| API
    API --> Guard[guardrails<br/>PII mask · injection check]
    API --> Pipe[RagPipeline]
    Pipe --> Ret[Retriever<br/>vector ± BM25 + RRF]
    Ret --> VS[(ChromaDB<br/>persistent)]
    Pipe --> LLM[LLMClient<br/>retry · timeout · stream]
    LLM --> OpenAI[(OpenAI<br/>embeddings + chat)]
    API --> Obs[observability<br/>JSON logs · request-id]
```

- **API layer is thin** — routers only validate input and call into `rag/` /
  `services/`; all logic is unit-testable without HTTP.
- **Ingestion**: PyMuPDF extracts text per page → tiktoken-aware recursive
  chunking (paragraph → sentence → word, with token overlap) → batched async
  embeddings → Chroma. `doc_id = SHA256(file)`, so re-ingesting a file replaces
  its chunks instead of duplicating them.
- **Retrieval**: query embedding → cosine top-k. With
  `RETRIEVAL_MODE=hybrid`, BM25 (`rank_bm25`) runs alongside and rankings merge
  via Reciprocal Rank Fusion (k=60).
- **Generation**: grounded prompt (cite `[doc, p.N]`, context-is-data, quote
  numbers exactly, no calculation) → token streaming → `sources` event.
- **Fallback**: if the best vector similarity < `MIN_SIMILARITY`, the LLM is
  skipped entirely and `"I don't know based on the provided documents."` is
  returned — cheaper and safer than letting the model hallucinate.

## Setup (local)

```bash
python3 -m venv --without-pip .venv
.venv/bin/python /tmp/get-pip.py          # or: apt install python3.x-venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env                      # set OPENAI_API_KEY
.venv/bin/uvicorn app.main:app --reload
```

## Docker

```bash
docker build -t findoc .
docker run -p 8000:8000 -v findoc-chroma:/data/chroma --env-file .env findoc
```

## API

```bash
# health
curl localhost:8000/health

# ingest a PDF (idempotent — same file returns same doc_id, no dupes)
curl -X POST localhost:8000/ingest -F "file=@data/raw/report.pdf"

# ask (SSE stream: token* -> sources -> done)
curl -N -X POST localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What was the revenue growth year over year?"}'
```

Response is `text/event-stream`:

```
event: token
data: {"text": "Revenue "}

event: sources
data: {"sources": [{"doc_name": "report.pdf", "page": 3, "score": 0.71}]}

event: done
data: {}
```

## Tests & eval

```bash
pytest                      # 13 tests, zero real OpenAI calls (dependency_overrides + fakes)
python -m eval.run_eval --mode all   # needs OPENAI_API_KEY + ingested docs
```

### Retrieval eval (golden set)

<!-- Fill after running: python -m eval.run_eval --mode all -->

| mode | k | Recall@k | MRR@k |
|---|---|---|---|
| vector | 3 | – | – |
| vector | 5 | – | – |
| hybrid | 3 | – | – |
| hybrid | 5 | – | – |

**Building the golden set:** for each chunk, ask an LLM —

```
Here is a chunk from a finance document (doc: {doc}, page: {page}):
{chunk}
Write 2 questions an analyst might ask that can be answered ONLY from this chunk.
Return JSON: [{"question": "...", "answer": "..."}]
```

then hand-curate ~20 items into `eval/golden_set.json` as
`{question, expected_doc, expected_pages}`.

## Design decisions & trade-offs

- **Chroma cosine space** → `score = 1 - distance` is a real similarity we can
  threshold. HNSW index is approximate — recall is high but not exact.
- **Per-page chunking** keeps `page` metadata exact at the cost of occasionally
  smaller chunks near page boundaries.
- **Token-level overlap** (tiktoken, not characters) matches how the embedding
  model actually "sees" text.
- **Similarity gate before the LLM** saves tokens and prevents confident
  hallucination on out-of-domain questions; the trade-off is borderline
  questions get refused.
- **Hybrid search**: finance docs are full of exact strings — section numbers,
  clause IDs, dates, figures — where BM25 beats dense vectors; vectors still
  handle paraphrase. RRF needs no score normalization between the two lists.
- **PII masking + injection regexes** are a first line of defence, not a
  guarantee — determined attackers will bypass regexes.
- **SSE over WebSocket**: unidirectional streaming fits HTTP semantics, works
  through proxies, and needs no extra protocol.

## Known limitations

- **Tables and numeric questions are weak**: PyMuPDF extracts table text as
  linear streams; row/column structure is lost, so "what was Q3 revenue vs Q2"
  style questions often fail. Fix would need table-aware extraction (e.g.
  camelot) + structured storage.
- **No reranking**: top-k from one retrieval pass; a cross-encoder reranker
  would improve precision at extra latency/cost.
- **No conversation memory**: each `/ask` is stateless.
- **Scanned PDFs**: image-only pages yield no text; would need OCR.
- **PII regexes are India-specific** (PAN/Aadhaar/+91 phone) and best-effort.
