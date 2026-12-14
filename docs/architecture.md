# 架构

```
             ┌────────────── plugins: rae.sources / rae.extractors / rae.llm_providers ──────────────┐
 sources ──► ingest (dedup, merge, cursor) ──► papers ──► extract (rule | llm, evidence-verified) ──► elements/concepts
                                                                                                   │
                                     CorpusView(domain, cutoff)  ◄─────────────────────────────────┘
                                     (the only read path; enforces time slicing)
                                                   │
             ┌─────────────────┬───────────────────┼────────────────────┬─────────────────────┐
         paradigm/          graph/            topics/findings      topics/generate        analytics/
       (cluster, merge,   (typed edges)      (gaps, conflicts,    (enumerate, beam)       (maps, trends)
        split)                                mechanisms)               │
                                                                scoring/features ──► topics/dedup (rank, pareto)
                                                                        │
                                                    planning/plan, scoring/llm_review (optional LLM)
                                                                        │
                                            backtest/runner (cutoff → future window → metrics → calibration)
                                            outcomes/service (real results → calibration)
```

## Snapshot

A `Snapshot` = (domain, cutoff). Paradigms, graph edges, findings and topics all belong to a snapshot, so a live
analysis (`cutoff=None`) and any number of backtests can coexist without interfering.

## Leakage rules

1. Only `CorpusView` reads papers/elements for analysis; with a cutoff it keeps `published_date < cutoff` and drops
   undated papers. `assert_no_leak()` runs on every load.
2. Citation counts are present-day values: hidden whenever a cutoff is set.
3. Extraction is per paper from that paper's own text, so stored elements carry no future information. Concept keys
   are string normalisation only. Concepts only enter a snapshot if they are mentioned in a pre-cutoff paper.
4. When papers appear in several sources, the **earliest** date is kept (e.g. the arXiv preprint date).
5. Backtests do not call LLMs (model training data post-dates historical cutoffs).

## Job model

`jobs/runner.py` stores `params`, `checkpoint.done_steps`, `progress`, `attempts`, `error`, `cost_usd`. Steps are
idempotent; ingestion also keeps a per-(domain, source, query) cursor, and extraction marks each paper per extractor
version, so a resumed job continues where it stopped.

## Scale notes

- Ingestion commits every page; extraction commits every 50 papers; topic inserts are batched by 5,000.
- Method × problem enumeration is a dense numpy matrix (|M|·|P|); with ~3,000 × 2,000 concepts this is 6M cells
  (fine in memory). Candidates beyond `max_candidates` are not materialised.
- Clustering switches from Ward to MiniBatch-KMeans above 4,000 papers.
