# Model card: passage reranker

A small LightGBM model that reorders retrieved passages so the ones most likely to hold the
answer come first. Optional and off by default.

**It was trained and measured on annual-report pages, not earnings calls.** Treat every number
here as evidence about annual reports.

| | |
| --- | --- |
| File | `models/reranker.txt` (272 KB, text) |
| Type | LambdaMART, 150 trees of up to 15 leaves |
| Input | Question and up to 100 candidates: 50 from keyword search, 50 from vector search |
| Output | The same passages in a new order |
| Training data | FinQA training split: 6,251 questions, 11,154 candidate lists, 627,872 rows |
| Training time | About 12 seconds on one CPU thread, after 30 seconds of feature building |
| Licence | MIT. FinQA is MIT too; its notice is in `models/README.md` |

## Features

| Feature | Meaning |
| --- | --- |
| `keyword_rank`, `keyword_score`, `keyword_relative` | Place and BM25 score in keyword search, and score relative to the best |
| `idf_coverage`, `bigram_coverage` | Share of the question's words (rare ones count more) and word pairs in the passage |
| `year_coverage`, `question_years` | Share of the question's years in the passage, and how many years it names |
| `question_length` | Distinct words in the question |
| `number_share`, `passage_length` | Share of the passage's words that are numbers, and its length |

The last row describes the passage whatever the question is. Vector similarity is not a feature.

## Results

FinQA test split, 1,147 questions. No test page appears in training. Brackets are 95% bootstrap
intervals.

| Annual-report pages | All pages, R@6 | All pages, MRR | Right report given, R@6 | Right report given, MRR |
| --- | --- | --- | --- | --- |
| BM25 | .486 | .392 | .891 | .725 |
| Reranked | .605 | .509 | .936 | .843 |
| Reranked, without the two passage features | .570 | .466 | .900 | .763 |
| Gain over BM25 | +.119 [.101, .140] | +.117 [.101, .133] | +.045 [.032, .059] | +.118 [.102, .134] |
| Gain without passage features | +.085 [.068, .103] | +.074 [.061, .086] | +.009 [−.001, .019] | +.038 [.028, .049] |

## Where the gain comes from, and where it hurts

**Much of it is learning that FinQA answers sit in tables.** In the test split 75% of questions
need a table row. Passages full of numbers get promoted. Without the two passage features, the
R@6 gain shrinks by about 30% over all pages and is no longer clear when the right report is
already known.

**Questions answered by text alone lose out when the report is known.** Their first result is
right less often:

| Right report given, share of evidence in the first result | BM25 | Reranked | Without passage features |
| --- | --- | --- | --- |
| Table evidence (706 questions) | .445 | .708 | .512 |
| Text evidence (283) | .811 | .769 | .853 |
| Both (158) | .345 | .349 | .327 |

Earnings calls are speech, with no tables. That is the case where this model is weaker.

## Limits

- Not measured on real earnings calls. On this project's two fictional calls, a review
  found 28 of 30 correct answers with it and 30 without. That is too small a test to conclude much,
  but it is no reason to turn it on for calls.
- All but three test questions are about companies that also appear in training.
- Trained on this project's BM25 scores. Postgres full-text scores are on another scale, so
  results with pgvector are unknown.
- The test split is not untouched. The model is fitted on the training split only, but the choice
  of features was narrowed after prototypes had been scored on dev and test, so the test numbers
  may be slightly flattering. Dev results, which show the same pattern, are in
  `docs/benchmarks/retrieval.json`.

## Use

```python
from earningsiq.rerank import LightGBMReranker  # pip install -e ".[rerank]"

engine.retriever.reranker = LightGBMReranker()
```

Retrain with `python -m benchmarks.retrieval train`.
