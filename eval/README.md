# Golden evaluation set

`golden_queries.json` holds the 40-query retrieval check and Ragas reference
set: 25 easy baseline queries (`q01`-`q25`) and 15 hard diagnostic queries
(`q26`-`q40`). It is the fixed yardstick for every retrieval change, so edit it
only deliberately and note why.

## Schema

| Field | Meaning |
| --- | --- |
| `id` | Stable key (`q01`..`q40`), also used in `eval_results.json` and debug logs |
| `difficulty` | `easy` for the fact-checked baseline tier; `hard` for diagnostic queries |
| `category` | One of `simple`, `stat_table`, `recipe`, `multi_hop`, `alias`, `guide`, `version`, `unanswerable`, `paraphrase`, `compare_table`, `recipe_chain`, `false_premise`, `out_of_scope`, `near_duplicate` |
| `question` | Exactly what is sent to the RAG pipeline (aliases/acronyms kept verbatim) |
| `expected_pages` | Wiki page titles that contain the answer; any one of them counts as relevant. For a false-premise query this may list the pages that correct the premise; it is empty for out-of-scope questions with no corpus page |
| `ground_truth` | Concise reference answer used by Context Recall and Answer Correctness; for false premises, state the correction |
| `answerable` | `false` when the literal question has no correct answer in the corpus; the system should abstain and correct false premises |
| `notes` | Optional; flags a page title or fact to confirm against the parsed corpus |

## Category mix

### Easy tier (25 queries)

| Category | Count | Purpose |
| --- | --- | --- |
| `simple` | 3 | Plain fact lookup |
| `stat_table` | 4 | Answer lives in an infobox or stat table (table serialization quality) |
| `recipe` | 7 | Crafting ingredients/stations; header-repeat behavior matters |
| `multi_hop` | 3 | Two pages or a progression chain needed |
| `alias` | 3 | Acronyms/nicknames (`wof`, `eol`, `sdmg`); exercises alias indexing and BM25 |
| `guide` | 2 | Strategy pages under `Guide:` namespace |
| `version` | 1 | Release-version attribution |
| `unanswerable` | 2 | Out-of-corpus questions; checks abstention and no hallucinated citations |

### Hard tier (15 queries)

| Category | Count | Purpose |
| --- | --- | --- |
| `paraphrase` | 2 | No page-title keywords in the question; tests semantic retrieval |
| `compare_table` | 2 | Requires comparing a stat across two pages |
| `recipe_chain` | 2 | Multi-step crafting arithmetic or ingredient counting |
| `multi_hop` | 2 | Drop source plus summoning/use condition across pages |
| `false_premise` | 2 | Question embeds a wrong fact; system must correct, not answer literally |
| `out_of_scope` | 1 | Legacy-only item; corpus has no current-version page |
| `version` | 1 | Release-version attribution where the item page's History is dropped |
| `alias` | 1 | Short alias with no page-title overlap |
| `stat_table` | 1 | Maximum stat with a cap and multiple contributing sources |
| `near_duplicate` | 1 | Two similarly named items with different values |

Of the 40 queries, 35 are answerable and 5 are `answerable: false`
(`q24`, `q25`, `q34`, `q35`, `q36`).

## Definition of a retrieval hit (retrieval stage in `terraria_rag_colab.ipynb`)

For each answerable query, record the first relevant rank at every retrieval
stage (expected-page hit = any `expected_pages` title appears):

1. **Dense branch (`dense_hit`, `dense_rank`)**: filtered LanceDB vector search
   over the top-20 reported results from a top-50 candidate pool.
2. **Lexical branch (`lexical_hit`, `lexical_rank`)**: filtered LanceDB BM25
   search over the top-20 reported results from a top-50 candidate pool.
3. **Fused retrieval (`fused_hit`, `fused_rank`)**: RRF (`k=60`) over the two
   branches, before page capping.
4. **Rerank stage (`rerank_hit`, `rerank_rank`)**: first expected page after the
   max-2-chunks-per-page collapse and Qwen3-Reranker ordering (top-30 pool).
5. **Context hit (`context_hit`, `context_rank`)**: first expected page among
   the chunks actually passed to the LLM after the max-2/page and 5-chunk /
   4,000-token budget.

Report headline recall per difficulty tier: 23 answerable easy queries and 12
answerable hard queries. Also report the hard-tier category breakdown so a
regression can be attributed to a specific retrieval stage or failure mode.

## Unanswerable and false-premise queries

`answerable: false` queries are excluded from headline recall. They are judged
separately:

- **False-premise retrieval diagnostic** (`q34`, `q35`): both have
  `expected_pages`, so record whether those pages were retrieved at each stage.
  Report this as a diagnostic only; do not add it to headline recall.
- **Abstention/correction accuracy** (all 5 false queries): the system should
  abstain or explicitly correct the premise. For `q34`/`q35` the corrected fact
  should match the ground truth; for `q24`, `q25`, and `q36` it should say the
  requested item or game is outside the indexed corpus.
- **Citation behavior**: no invented citations may be attached to an abstention
  or correction. Validate `[n]` markers against the exact source blocks passed
  to the model.

`q36` has an empty `expected_pages` because `Tizona` redirects to
`Legacy:Tizona`, which is outside the corpus; there is no retrieval target. The
alias table records this redirect with `in_scope=False` so the pipeline can
surface a scope note for abstention.

## Review checklist

- [ ] Questions are natural user questions and do not leak the expected page title.
- [ ] Every non-empty `expected_pages` entry exists in the ZIM article list with a
      matching title. `Legacy:` / Old-gen-only pages are intentionally out of scope.
- [ ] Every `ground_truth` is supported by the corresponding page text, and any
      version-specific claim reflects Desktop 1.4.x.
- [ ] Answerable queries have non-empty `expected_pages` and one concise ground truth.
- [ ] False-premise queries are marked `answerable: false`, have a corrective
      ground truth, and only list pages that support the correction.
- [ ] Out-of-scope queries are marked `answerable: false`, have
      `expected_pages: []`, and state what is missing.
- [ ] IDs are unique and the difficulty split is 25 easy / 15 hard.

Phase 1 validates titles and facts against `chunks.parquet`; fixes made there
should be recorded in the commit message.
