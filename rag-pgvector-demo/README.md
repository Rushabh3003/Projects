# RAG demo: CSV → pgvector → Claude

A minimal, readable retrieval-augmented generation pipeline. One CSV row becomes one
document, embedded locally and stored in Postgres via pgvector. Retrieval runs with no
API key; Claude is used only for the final answer, and only if a key is present.

```
CSV row ──► Document ──► MiniLM embedding ──► pgvector ──► top-k similarity ──► Claude
```

## Run it

```bash
# 1. Vector store
docker compose up -d

# 2. Python deps
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 3. Config
cp .env.example .env        # set CSV_PATH; add ANTHROPIC_API_KEY for generation

# 4. Load your CSV (safe to re-run -- the collection is rebuilt each time)
.venv/bin/python ingest.py

# 5. Ask
.venv/bin/python query.py "your question here"
```

`data/sample.csv` is included so you can run steps 4–5 immediately. Point `CSV_PATH` at
your own file and re-run `ingest.py` — no code changes needed.

Tear down with `docker compose down` (add `-v` to also drop the stored vectors).

## Design decisions

**One row = one document, not fixed-size chunks.** A CSV row is already a self-contained
record. Splitting it at 500 characters would cut a fact away from the columns that
identify it, and stitching arbitrary rows into one chunk would blur two unrelated
records into one embedding. Chunking is for long prose; rows are pre-chunked.

**Generic column handling.** `ingest.py` inspects the dataframe rather than a hardcoded
schema. A column goes into `page_content` if its name looks like a text field
(`title`, `body`, `description`, …) or if its string values average ≥ 25 characters.
Everything else — ids, categories, dates, numbers — becomes metadata. Only what's in
`page_content` is embedded and therefore searchable; metadata rides along for display
and future filtering. Two knobs at the top of `ingest.py` (`TEXT_COLUMN_HINTS`,
`MIN_AVG_TEXT_LEN`) tune this per CSV, and the script prints the split it chose so you
can sanity-check it before trusting the results.

**Local embeddings, remote generation.** `all-MiniLM-L6-v2` runs on CPU with no API key,
so retrieval — the part you iterate on — is free and offline. Claude is called once per
question, at the end. This also keeps the failure modes separable: bad retrieval and bad
generation look different and are debugged separately.

**Grounding is enforced by prompt, not by hope.** The prompt says answer *only* from the
retrieved rows and gives an exact fallback sentence for "not in the context". The
retrieved rows are printed before the answer, so you can always see what the model was
given and judge whether the answer is grounded.

**`pre_delete_collection=True`.** Ingest drops and rebuilds the collection, so re-running
it is idempotent. Correct for a demo; wrong for production, where you want incremental
upserts keyed on a stable row id.

**Distance, not similarity.** `similarity_search_with_score` on PGVector returns cosine
*distance* — lower is closer. Scores are printed raw rather than converted, because the
raw number is what you'll see when debugging.

## Where retrieval breaks

This is the part worth talking through with an engineer.

**Semantically similar ≠ relevant.** The embedding puts "how do I cancel my order" near
"how do I cancel my subscription". Both are about cancelling; only one answers the
question. Nothing in this pipeline can tell them apart — vector similarity measures
topical closeness, not whether a row contains the answer. Negation is the sharpest
version: "refunds are available" and "refunds are not available" embed almost
identically.

**No re-ranking.** The k=4 rows come straight from the vector index. A bi-encoder
embeds the query and the row *independently*, so their comparison never actually reads
one in light of the other. A cross-encoder re-ranker does, and typically fixes ordering
that vector search gets wrong. Retrieve ~25 and re-rank down to 4 — this is usually the
single highest-value addition.

**Metadata filtering is unused.** Every ingested row carries structured metadata
(category, year, id) and none of it constrains the search. "What changed in 2025" scans
all years; a pre-filter on `year` would make that query trivially correct.
`similarity_search(query, k=4, filter={"category": {"$eq": "retrieval"}})` already works
in `langchain-postgres` — it just isn't wired to anything, because doing it properly
means parsing intent out of the question.

**Fixed k with no floor.** k=4 always returns 4 rows, even when the corpus contains
nothing relevant. The four nearest rows to an unanswerable question are still returned
and still handed to the model — the prompt is the only thing stopping a confident,
ungrounded answer. A distance threshold that drops weak hits would be more honest.

**Exact terms embed poorly.** Product codes, SKUs, error numbers, surnames — dense
vectors represent these badly. Keyword search handles them well. Hybrid retrieval (BM25
+ vectors) is the fix, and pgvector sits in Postgres alongside `tsvector`, so both live
in one query.

**Row size is uncontrolled.** A row with one long text column and a row with six short
ones produce embeddings of very different specificity. Long rows dilute; short rows are
underdetermined. Neither is detected here.

### What I'd do next, in order

1. **Cross-encoder re-ranker** over ~25 candidates → top 4. Biggest quality win per line
   of code.
2. **A small eval set** — 20 real questions with the row that should be retrieved.
   Measure recall@k *before* tuning anything else; otherwise every later change is guesswork.
3. **Hybrid search** (Postgres full-text + vector) for identifiers and names.
4. **Metadata pre-filtering** on the obvious dimensions (date, category).
5. **Incremental upserts** keyed on row id, replacing `pre_delete_collection`.
6. **Citations in the answer** — return the row ids the model used, and verify the claim
   actually appears in those rows.
