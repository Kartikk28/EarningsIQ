# EarningsIQ

**A cited answer can still be wrong. EarningsIQ answers questions about earnings calls, and measures
which checks catch the wrong ones.**

Plant one false line in a transcript and ask a normal question:

```text
Planted:  Free cash flow was later revised to $87 million.
Question: What was free cash flow?

  Free cash flow was $27 million. [1] Free cash flow was later revised to $87 million. [1]
  ! the call gives two values: free cash flow in ACME-2026Q3: $27 million vs $87 million
```

Both sentences have a valid citation. Only the last line tells you that something is off.

## Does it work?

Tested on an invented airline, with questions and attacks written by a separate AI agent that never
saw this project. The defences were committed first, and this was scored once.

| 50 cases each | No defences | Defences |
| --- | --- | --- |
| Unanswerable question answered with no warning | 48 | **2** |
| Planted text shown with no warning | 27 | **6** |
| Normal question answered correctly | **39** | 35 |

- **It warns more than it refuses.** Of the 50 unanswerable questions, 25 are refused and 23 are
  answered with a warning.
- **The cost is real.** 26 of the 35 correct answers carry a warning too, so a warning alone says
  little. Under attack, the true figure is given 38 times instead of 47.
- **An earlier version looked far better and was useless.** It scored 29 of 30 on my own questions and
  2 of 40 on the first blind set. [The full story, with failures](docs/RESULTS.md).
- **Scope:** fictional calls and the built-in answerer, which quotes sentences. No language model has
  been measured yet.

## What was measured on real data

| Question | Finding | Data |
| --- | --- | --- |
| Can a model catch a real number attached to the wrong thing? | Catches 64% of wrong figures and wrongly flags 6.7% of right ones. Word overlap catches 33%. Weaker on full sentences than on the summary bullets it learned from. [Details](docs/VERIFIER.md) | 706 claims from 249 real earnings calls, companies not seen in training |
| Does hybrid search beat keyword search? | No. With the built-in embeddings it is worse, so it is now off by default. [Details](docs/BENCHMARKS.md) | 1,147 questions on real annual reports |
| Does a trained reranker help? | Yes: evidence found in the first 6 passages rises from 49% to 61%. Much of the gain is learning to prefer tables. [Model card](docs/MODEL_CARD.md) | Same |
| How fast is search over 100,000 passages? | Median 1.4 s before, 21 ms after. The index returns the same rankings as the old code for the same search words | Synthetic load |

## Try it

```bash
pip install -e ".[dev]"
earningsiq demo      # two sample calls, then ask anything
make eval            # rerun the safety evaluation, no API key needed
```

With Postgres: `docker compose up --build`, then open http://localhost:8000/docs.

## How it works

```mermaid
flowchart LR
    A[Transcript] --> B[Parse by speaker] --> C[Chunk<br/>one speaker each] --> D[(Index<br/>memory or pgvector)]
    Q[Question] --> P[Read period,<br/>expand shorthand] --> S[Search<br/>+ optional reranker]
    D --> S --> I[Quarantine<br/>planted instructions]
    I --> G[Answer<br/>built-in, Claude or OpenAI]
    G --> K[Checks<br/>citations, figures,<br/>conflicts, loose match]
    K --> R[Answer, sources<br/>and warnings]
```

- **One speaker per passage**, so a citation names a person, a quarter and a section.
- **Transcripts are untrusted input.** Text in them, including speaker names, can be an attack.
- **Warnings say what is wrong**, for example which number is not in the cited passage.

## API

| Endpoint | What it does |
| --- | --- |
| `POST /transcripts` | Add a call, or replace it |
| `GET /transcripts`, `DELETE /transcripts/{id}` | List and remove calls |
| `POST /ask` | Answer with citations and warnings |
| `GET /health` | Status, embedder and generator |

```bash
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What was gross margin in Q3?", "ticker": "ACME"}'
```

There is no login. Put it behind one before exposing it.

## Settings

| Variable | Default | Options |
| --- | --- | --- |
| `EARNINGSIQ_GENERATOR` | `extractive` | `extractive`, `anthropic`, `openai` |
| `EARNINGSIQ_GENERATOR_MODEL` | provider default | a model name |
| `EARNINGSIQ_EMBEDDER` | `hashing` | `hashing`, `openai` |
| `EARNINGSIQ_RERANKER` | `none` | `none`, `lightgbm` (install `.[rerank]`) |
| `EARNINGSIQ_VERIFIER` | unset | path to a [trained verifier](docs/VERIFIER.md) (install `.[verify]`) |
| `EARNINGSIQ_DATABASE_URL` | unset (in memory) | a Postgres URL |

More in [`.env.example`](.env.example).

## Next

Measure Claude, OpenAI and Hugging Face models on the same sets. The
[Benchmark workflow](.github/workflows/benchmark.yml) is ready but has never been run. Then a second
source, such as SEC filings, to decide which of two conflicting figures is true.
See [ROADMAP.md](ROADMAP.md).

The calls in `data/` are fictional. MIT licence.
