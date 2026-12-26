# Terraria Official Wiki RAG

A local, evaluation-driven RAG system over the official Terraria Wiki ZIM,
sized for a Colab free T4 (15 GB VRAM). The serving stack is deliberately
complete rather than a dense-only prototype:

- **LanceDB** as the single embedded serving store: vectors, native BM25
  full-text search, scalar metadata indexes, SQL-style filters, and versioned
  snapshot archives.
- **Qwen3-Embedding-0.6B** for normalized 1024-d dense retrieval.
- **BM25 + RRF hybrid retrieval** over a metadata-rich chunk table, with
  redirect/acronym aliases indexed into the lexical branch.
- **Qwen3-Reranker-0.6B** cross-encoder reranking before context selection.
- **Qwen3.5-9B** (Q4_K_M, llama.cpp) for grounded generation with `[n]`
  citations and abstention/false-premise handling.
- **Ragas** scoring offline on CPU with `gemini-3.5-flash-lite` (switchable to
  Gemma 4 in the notebook config cell), plus
  deterministic retrieval, abstention, and citation metrics.

## Pipeline

Everything runs top-to-bottom in one Colab notebook on a T4 runtime:
`notebooks/terraria_rag_colab.ipynb`.

| Stage | Output |
| --- | --- |
| Inspect + validate golden pages | ZIM scan summary, missing-page assertion |
| Parse + chunk + aliases | `chunks.parquet`, `aliases.parquet`, `parse_manifest.json` |
| Embed + build LanceDB | `lancedb.tar.gz`, `index_manifest.json` |
| Retrieve + rerank (40 queries) | `retrieval_results.json`, `retrieval_debug.json` |
| Generate cited answers | `eval_results.json` |
| Summary + Ragas | `ragas_scores.csv`, optional `ragas_extra_scores.csv`, per-tier retrieval metrics |

The Drive project root is `/content/drive/MyDrive/RAG/terraria-wiki-rag/`:

```text
data/raw/terraria.wiki.gg_en_all_full_2026-10.zim   # source corpus (read in place)
data/processed/                                     # chunks.parquet, aliases.parquet,
                                                    # parse_manifest.json, lancedb.tar.gz,
                                                    # index_manifest.json
runs/<run_id>/                                      # eval_results.json, retrieval_debug.json,
                                                    # ragas_scores.csv, ragas_extra_scores.csv,
                                                    # config.json
notebooks/                                          # unused; notebook code lives in Git
```

The serving LanceDB dataset is built and queried on local disk under
`/content/data/processed/lancedb/` for fast I/O, then archived to Drive as a
single `.tar.gz` snapshot with a manifest. The `.zim` is never copied.

## Repository layout

```text
notebooks/
  terraria_rag_colab.ipynb # single notebook: parse → index → RAG → eval → chat
docs/
  kaggle.md                # Kaggle contingency setup and dataset layout
  references.md            # architecture decisions mapped to papers
eval/
  golden_queries.json      # 40 fixed golden queries (25 easy + 15 hard)
  README.md                # schema, retrieval stages, review checklist
src/terraria_rag/
  config.py                # paths, models, limits, retrieval settings
  chunking.py              # HTML cleanup, sections, tables, chunk metadata
  aliases.py               # redirects, acronyms, query expansion, lexical text
  index.py                 # LanceDB schema/index/search/snapshot helpers
  retrieval.py             # RRF, branch fusion, anchored reranking, contexts
  rerank.py                # Qwen3-Reranker-0.6B wrapper
  assistant.py             # shared grounded answer path + interactive Q&A loop
  ui.py                    # Gradio chat interface for Colab/Kaggle
  prompts.py               # grounded citation/abstention prompts
  citations.py             # [n] extraction, validation, Markdown sources
  evaluation.py            # first-relevant rank, hit@k, MRR, tier summary
  ragas_eval.py            # resumable/throttled Ragas evaluation
  environment.py           # Colab/Kaggle detection, Kaggle input discovery
  embed.py                 # Qwen3-Embedding wrapper + resumable checkpoints
  generate.py              # llama.cpp generator wrapper
tests/                     # CPU-only pytest suite with fixture HTML
pyproject.toml             # package metadata + pinned cpu / t4 / dev extras
```

Dependencies are pinned in `pyproject.toml` extras (`cpu`, `t4`, `dev`).
Base dependencies are only what the importable package needs; `torch` is
deliberately not pinned so Colab's build stays intact. Install the extra for
the runtime you are on:

```bash
pip install -e ".[cpu]"   # parse + Ragas, CPU runtime
pip install -e ".[t4]"    # embedding + LanceDB + rerank + inference, T4 runtime
pip install -e ".[ui]"    # optional Gradio chat UI
```

## Interactive chat

Set `RUN_INTERACTIVE_CHAT = True` in the notebook config cell and run the final
chat cell. `CHAT_MODE = "gradio"` (default) launches a Gradio chat interface;
set `CHAT_MODE = "text"` for the console loop. Each question is answered
independently — the UI transcript is display-only and is never passed to the
model as conversation history.

- On Kaggle, Gradio launches with `share=True` and prints a public
  `*.gradio.live` link (Internet must be On). `GRADIO_SHARE = False` disables it.
- On Colab, the UI renders inline by default. Set `GRADIO_SHARE = True` to also
  create a public share link.
- The share link is temporary and unauthenticated; stop the cell to shut the
  server down and free GPU memory.

## Local development

The package requires Python >= 3.11; target Python 3.13 to match the Colab
runtime. The unit tests include LanceDB integration tests through the `dev`
extra:

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m pytest
```

## Build status

- [x] **Architecture baseline** — package scaffolding, metadata-rich chunking,
  alias/redirect helpers, LanceDB schema/search/snapshot helpers, hybrid
  retrieval/rerank pipeline, prompts, citations, embedding and llama.cpp
  wrappers, Ragas evaluation helpers, 40-query golden set, eval docs, Drive
  layout + dependency consolidation
- [x] **Single Colab notebook** — `notebooks/terraria_rag_colab.ipynb`
  orchestrates parse → embed/index → retrieval → generation → evaluation
- [ ] **Phase 1** — run the notebook on the ZIM, validate golden pages against
  the corpus, and inspect parsed/indexed artifacts
- [ ] **Phase 2** — run full inference + Ragas baseline and review per-tier and
  per-category metrics

## Key contracts

- `chunks.parquet` columns: `row_id` (int, contiguous `0..N-1`), `chunk_id`
  (stable content-derived string), `page_title`, `namespace` (`main`/`guide`),
  `section_title`, `section_path`, `chunk_type` (`prose`/`table`/`mixed`),
  `chunk_index`, `url`, `text` (starts with `[Page: X | Section: Y]`),
  `token_count` (computed after the header is prepended), `char_count`,
  `content_hash`, `aliases`, `lexical_text`, `source_path`, `snapshot`.
- `aliases.parquet` columns: `alias`, `normalized`, `canonical_title`, `kind`,
  `in_scope`. Out-of-scope redirects such as `Tizona → Legacy:Tizona` are kept
  with `in_scope=False` for abstention diagnostics.
- Corpus scope: mainspace + `Guide:` only; `File:`, `Category:`, `Template:`,
  `Legacy:` and other namespaces are excluded. `History`, `Trivia`,
  `References`, `Gallery`, `Quotes`, `See also`, `External links`, navigation,
  and footnotes sections are dropped; infobox/stat/recipe tables are kept.
- LanceDB serving table: all chunk metadata plus `vector[1024]`; native BM25
  FTS on `lexical_text`; scalar indexes on `namespace`, `chunk_type`,
  `snapshot`, `page_title`, and `token_count`.
- Retrieval: filtered dense top-50 + filtered BM25 top-50 → RRF (`k=60`) →
  max 2 chunks/page → rerank up to 30 candidates → select max 5 chunks and
  4,000 tokens of context. Multi-page stat/comparison questions also guarantee
  each explicitly named page's Introduction/stat chunk is represented. Uncited
  or out-of-range `[n]` markers are ignored.
- Evaluation inputs/outputs are versioned per run; see `eval/README.md`.
