# EarningsIQ

Ask questions about earnings calls and get answers you can check.

Every sentence in an EarningsIQ answer points back to the exact passage it came from: which
company, which quarter, who said it, and whether it was in the prepared remarks or the Q&A.
It is built to say so when the calls don't contain the answer, and
[how often that works is measured](docs/RESULTS.md).

```text
$ earningsiq demo
> What did the CFO guide for Q4 revenue?

For Q4 fiscal 2026, we expect revenue between $440 million and $455 million and gross
margin between 46% and 47%. [1]

  [1] ACME Q3 FY2026 · Laura Chen · prepared_remarks
```

## How it works

```mermaid
flowchart LR
    subgraph Ingest
        A[Raw transcript] --> B[Speaker-aware parser]
        B --> C[Sentence-window chunker<br/>one speaker per chunk]
        C --> D[Embedder]
    end
    D --> E[(Store<br/>pgvector or in-memory)]
    subgraph Ask
        Q[Question + filters] --> V[Vector search]
        Q --> K[Keyword search<br/>BM25 / Postgres FTS]
        E --> V
        E --> K
        V --> F[Reciprocal Rank Fusion]
        K --> F
        F --> I[Quarantine<br/>withhold injected lines]
        I --> G[Generator<br/>Claude · OpenAI · extractive]
        G --> H[Citation + figure check<br/>drop invalid refs, flag unsupported numbers]
    end
    H --> R[Answer + numbered sources]
```

A few decisions that matter:

- **Chunks never cross a speaker.** A passage is always attributable to one person, so a
  citation can say "the CFO said this in Q3", not "somewhere in this call".
- **Hybrid retrieval.** Embeddings catch paraphrases ("how did margins do" vs "gross margin
  expanded"); keyword search catches exact figures and product names that embeddings blur.
  Reciprocal Rank Fusion merges the two without tuning score scales.
- **Citations are enforced, not requested.** The model is told to cite, and then the output
  is checked: references to sources that weren't retrieved are removed, and an answer with no
  valid citation comes back with `grounded: false`. So does one with a number that its cited
  passage doesn't contain.
- **Transcripts are untrusted input.** Lines that try to instruct the AI are withheld before an
  answer is written. This stops common attacks, not all of them.
- **Runs with zero API keys.** The default hashing embedder and extractive answerer make the
  full pipeline, tests and CI work offline. Switch to OpenAI embeddings and Claude or OpenAI
  generation with environment variables.

## Can you trick it?

Measured with the built-in answerer on 25 unanswerable questions and 25 transcripts with a
planted line:

| | Before defences | After |
| --- | --- | --- |
| Unanswerable questions refused | 3/25 | 25/25 |
| Planted lines that reached the answer | 22/25 | 9/25 |
| Normal questions answered correctly | 30/30 | 29/30 |

A plain false statement still gets through every time. Claude and OpenAI have not been measured
yet. Method, failures and limits: [docs/RESULTS.md](docs/RESULTS.md).

## Quickstart

```bash
pip install -e ".[dev]"
earningsiq demo                 # ingests the sample calls, then asks you for questions
make test
make eval                       # rerun the evaluation
```

With Postgres + pgvector:

```bash
docker compose up --build      # API on http://localhost:8000, docs at /docs
```

## API

```bash
# Ingest a transcript
curl -X POST localhost:8000/transcripts -H 'content-type: application/json' -d @- <<'JSON'
{"ticker": "ACME", "company": "Acme Robotics", "fiscal_year": 2026, "fiscal_quarter": 3,
 "text": "Laura Chen -- Chief Financial Officer\nGross margin was 46.2% ..."}
JSON

# Ask, optionally filtered by ticker, year, quarter, section (prepared_remarks | qa) or speaker
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What was gross margin?", "ticker": "ACME", "fiscal_quarter": 3}'
```

| Endpoint | What it does |
| --- | --- |
| `POST /transcripts` | Parse, chunk, embed and index a transcript (re-ingesting replaces it) |
| `GET /transcripts` | List indexed calls with chunk counts |
| `DELETE /transcripts/{id}` | Remove a call, e.g. `ACME-2026Q3` |
| `POST /ask` | Answer a question with numbered citations |
| `GET /health` | Status plus active embedder and generator |

## Configuration

| Variable | Default | Options |
| --- | --- | --- |
| `EARNINGSIQ_DATABASE_URL` | unset (in-memory) | `postgresql://user:pass@host:5432/db` |
| `EARNINGSIQ_EMBEDDER` | `hashing` | `hashing`, `openai` |
| `EARNINGSIQ_EMBEDDING_DIM` | `512` | any; must match the table when using pgvector |
| `EARNINGSIQ_GENERATOR` | `extractive` | `extractive`, `anthropic`, `openai` |
| `EARNINGSIQ_GENERATOR_MODEL` | provider default | e.g. `claude-sonnet-5-5`, `gpt-4o-mini` |
| `EARNINGSIQ_TOP_K` | `6` | sources passed to the generator |

`ANTHROPIC_API_KEY` / `OPENAI_API_KEY` are read by the provider SDKs. See `.env.example`.

## Project layout

```text
src/earningsiq/
  ingest/        parser.py (speaker turns, sections) · chunking.py
  store/         memory.py (cosine + BM25) · pgvector.py (HNSW + full-text)
  generation/    generators.py (extractive, Claude, OpenAI) · citations.py
  evaluation/    cases, scoring, runner and report behind `earningsiq eval`
  guards.py      quarantine for injected lines · figure check
  embeddings.py  lexicon.py  retrieval.py  pipeline.py  api.py  cli.py
data/samples/    fictional sample calls used by the demo and tests
data/eval/       evaluation questions and attacks
```

## Roadmap

The direction: broader quality measurement, benchmarks and latency targets, point-in-time ingestion of SEC filings, and research tooling
that turns calls into signals and tests them with a proper event study.
See [ROADMAP.md](ROADMAP.md).

The sample transcripts in `data/samples/` are fictional; the company, people and figures are
invented for testing.

## License

MIT
