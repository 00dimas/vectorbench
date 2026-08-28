# VectorBench

Benchmark vector databases on recall@k, latency, and resource usage — decide with data, not
vendor hype.

## What it does

VectorBench runs the same query set against multiple vector databases and reports how they
compare. Every adapter indexes and queries the exact same precomputed vectors, so differences
in the results reflect the database, not the embedding.

- **Uniform adapter interface** — `build_index`, `query`, `close`; adding a new backend never
  touches the runner, metrics, or report.
- **Real, working adapters** for Chroma and Qdrant, both running embedded (on-disk, no server),
  plus a real Postgres/pgvector adapter for anyone with a live instance to point it at.
- **recall@k measured the standard way** — ground truth is exact brute-force nearest-neighbor
  search over the same corpus, computed once per query; recall@k is how well each adapter's
  approximate search matches that exact reference, exactly as ann-benchmarks-style tools define
  it.
- **Latency (p50/p95), index build time, and peak RSS** collected per adapter run.
- **Markdown/JSON comparison reports**, and an explicit refusal to declare a "winner" — tradeoffs
  are reported as they are.

## Architecture

```text
Dataset (documents + queries) → Embed once (deterministic, offline)
  → Build index per adapter → Run query set → Brute-force ground truth
  → Metrics (recall@k, latency, resource) → Comparison report
```

## Tech stack

| Layer | Component |
|---|---|
| Language | Python (Click CLI) |
| Vector DBs | Chroma (embedded), Qdrant (embedded), pgvector (real Postgres) |
| Embedding | A deterministic offline hash embedding — see below |
| Report | Markdown or JSON |

## Replicating this project

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest

vectorbench list-adapters
vectorbench run --dataset datasets/sample.json --adapters chroma,qdrant --k 5
```

Chroma and Qdrant run in embedded/on-disk mode — no Docker or server required. A bundled sample
dataset (`datasets/sample.json`, 20 documents across three themes) is used by default; point
`--dataset` at your own `{"name", "documents": [{"id","text"}], "queries": [{"id","text"}]}`
JSON file to benchmark something representative of your actual use case.

### Why a deterministic embedding, not a real model

VectorBench measures how vector databases index and query a *fixed* set of vectors — the
embedding model itself is orthogonal to that and would just add a network dependency and
run-to-run drift. `vectorbench/embeddings.py` hashes tokens into a normalized vector
deterministically: the same text always produces the exact same vector, with no download and no
randomness, so a benchmark run is reproducible byte-for-byte. Swap in a real embedding model in
`datasets.py`'s `embed` callback if you want to benchmark actual semantic retrieval quality
instead of pure database behavior — the two are genuinely different questions.

### Adding pgvector

```bash
pip install -e ".[pgvector]"
export VECTORBENCH_PG_DSN="postgresql://user:pass@localhost:5432/vectorbench"
vectorbench run --dataset datasets/sample.json --adapters chroma,qdrant,pgvector
```

The pgvector adapter needs the `vector` extension enabled on the target database and creates/
drops its own table per run. Its ivfflat index needs a reasonably large corpus to be meaningful
— on a tiny dataset Postgres may just sequential-scan, which is still correct, just not
representative of how it behaves at scale. This adapter's tests are skipped automatically
unless `VECTORBENCH_PG_DSN` and the optional `psycopg` dependency are both present.

### Reading the report

```bash
vectorbench run --dataset datasets/sample.json --adapters chroma,qdrant --format json --output reports/run.json
```

`peak_rss_mb` is the benchmarking process's peak resident set size — a meaningful proxy for
memory footprint for the embedded adapters (which run in-process), but only reflects the client
for pgvector, not the Postgres server. It is also a process-wide high-water mark: running
several adapters in one `vectorbench run` invocation means later rows include earlier adapters'
memory too. For an isolated reading, benchmark one adapter per invocation.

## Notes

**No winners, just tradeoffs.** Every report ends with a reminder that recall, latency, and
resource usage should be read together against your own constraints — this tool exists to
inform that decision, not to make it for you.
