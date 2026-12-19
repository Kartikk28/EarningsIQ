# Benchmarks

Does hybrid search beat plain keyword search? Not with the built-in hashing embeddings. On real
company filings it was no better than BM25 alone, and after BM25 was improved it is worse when
searching everything. A small trained reranker helped most.

**The retrieval numbers come from annual-report pages, not earnings calls.** Of the four public
datasets checked, none has earnings calls with marked evidence.

## Retrieval

**Data.** [FinQA](https://github.com/czyssrs/FinQA) (MIT): 2,789 pages from S&P 500 annual
reports, split into 18,016 passages, with questions whose supporting sentences and table rows were
marked by people. The results below use the 1,147 test questions.

**Two settings.** *All pages* searches everything. Many FinQA questions never name the company, so
this is hard and partly unanswerable. *Right report given* filters by company and year, as a user
of the API can.

**Measures.** R@6 is the share of marked evidence found in the first 6 passages, the number
EarningsIQ passes to the answerer. MRR rewards ranking the first useful passage higher.

| Annual-report pages | All pages, R@6 | All pages, MRR | Right report, R@6 | Right report, MRR |
| --- | --- | --- | --- | --- |
| Before: BM25 with synonyms | .445 | .362 | .881 | .709 |
| Before: hybrid (default) | .441 | .350 | .886 | .719 |
| Hashing embeddings only | .344 | .261 | .839 | .685 |
| Now: BM25 | .486 | .392 | .891 | .725 |
| Now: hybrid (default) | .448 | .357 | .888 | .726 |
| Now: hybrid + reranker (opt-in) | .605 | .509 | .936 | .843 |

Differences in R@6, with 95% bootstrap intervals over questions:

| Annual-report pages | All pages | Right report |
| --- | --- | --- |
| Hybrid minus BM25, before | −.004 [−.025, .017] | +.004 [−.009, .017] |
| Hybrid minus BM25, now | −.038 [−.058, −.019] | −.004 [−.016, .009] |
| BM25: synonyms as a fallback, minus always | +.041 [.030, .053] | +.010 [.004, .016] |
| Reranker minus BM25 | +.119 [.101, .140] | +.045 [.032, .059] |

What this says:

- **Adding synonyms to every search hurt.** "Revenue" also matched every "sales". Synonyms are now
  tried only when the question's own words match nothing. On the fictional sample calls, removing
  them completely lost one answer (29 to 28 of 30, measured on that version); the fallback keeps it.
- **Hashing embeddings match words, not meaning**, so they add little that BM25 lacks. This says
  nothing about hybrid search with a real embedding model, which has not been measured.
- **For the default embedder, BM25 alone is the better choice**, so EarningsIQ now uses it alone
  unless the reranker is on. In the tables, "hybrid (default)" is the `Retriever` class's default.
- **Much of the reranker's gain comes from favouring passages full of numbers**, because FinQA
  answers are mostly in tables. For text-only questions with the report known, its first result is
  right less often than BM25's (.769 against .811). See the [model card](MODEL_CARD.md).

Over all pages, a question takes 2.6 ms at the median with hybrid search and 4.1 ms with the
reranker (95th percentile 3.0 and 4.8 ms; passage features cached).

The "before" rows used the synonym list of that version. It has grown since, so rerunning them gives
slightly lower numbers. The "now" rows are unaffected.

## Speed of the in-memory store

Synthetic load: 150-word passages shuffled from FinQA sentences, 50 per transcript. One thread of a
shared 2-CPU machine. Each cell is the median of three rounds, with the lowest and highest round in
brackets. Times are in milliseconds and cover one keyword search plus one vector search.

| Passages | Search over | Before, p50 | After, p50 | Before, p95 | After, p95 |
| --- | --- | --- | --- | --- | --- |
| 10,000 | all | 126 [126–126] | 1.65 [1.58–1.70] | 138 [138–141] | 1.96 [1.94–2.06] |
| 10,000 | one transcript | 2.48 [2.47–2.48] | 0.52 [0.49–0.53] | 2.68 [2.61–2.69] | 0.69 [0.65–0.72] |
| 100,000 | all | 1,421 [1,409–1,436] | 20.6 [20.2–21.0] | 1,591 [1,583–1,637] | 24.2 [23.1–24.8] |
| 100,000 | one transcript | 20.4 [20.3–20.5] | 1.90 [1.90–1.95] | 21.7 [20.8–22.0] | 2.37 [2.30–2.39] |

10,000 passages used 200 queries per round; 100,000 used 40, so its p95 rests on few queries.

Adding 100,000 passages, one transcript at a time, took 72 s before and 12 s after (one run each,
embedding not included). At 10,000 it got slightly slower, from 0.97 s to 1.15 s, because the index
is now built up front.

The old store read every word of every passage for each question, and copied the whole vector table.
The new one keeps an index from words to passages.

**Same rankings.** Keyword results matched the old code exactly, scores included, on all 240
benchmark queries and in randomised tests with filters, deletes and replacements. Vector scores
matched at every rank. Passages with equal scores now come back in a fixed order, which the old code
did not guarantee for vector search. Dropping synonyms changes which words are searched; that is
compared separately above.

## Not measured

- **Real embedding models, cross-encoders, Claude and OpenAI.** The *Benchmark* workflow can run
  them, but it has never been run. Its logic is tested only with stand-ins.
- **The Postgres store.** Its keyword ranking is not BM25, so these results do not carry over.
- **Real earnings calls.**

## Reproduce it

```bash
pip install -e ".[dev,rerank]"
python scripts/fetch_finqa.py                # 104 MB, pinned commit, checked by SHA-256
python -m benchmarks.retrieval train         # about 1 minute
python -m benchmarks.retrieval eval          # about 1.5 minutes
python -m benchmarks.perf --chunks 10000 --queries 200     # about 3 minutes
python -m benchmarks.perf --chunks 100000 --queries 40     # about 10 minutes
```

Raw results, including the dev split: [`docs/benchmarks/`](benchmarks/).

**Real models** run from GitHub: *Actions → Benchmark → Run workflow*.

- `hf` needs no key. It compares an embedding model and a cross-encoder with BM25 on CPU, and stops
  after 60 minutes.
- `llm` scores whether a model's citations point at the marked evidence. Put the API key in an
  environment named `benchmark`, and enter the provider's current prices. It stops before a request
  that could pass your spending limit, and after 30 minutes. Set a limit with the provider too.
