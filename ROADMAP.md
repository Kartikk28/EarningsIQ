# Roadmap

One question drives this project: when can a cited answer be trusted? Work that does not help to
answer it is left out on purpose.

## Next
- [ ] **Language model in the market study**: the words were only counted; have a model read them
- [ ] **Adjusted and reported earnings**: tell them apart when comparing with guidance
- [ ] **Language models**: run the evaluation on Claude and OpenAI models, and publish it either way
- [ ] **Semantic search**: run the Hugging Face benchmark (embeddings and a cross-encoder)
- [ ] **Answerability model**: replace word matching for "does this passage answer the question?";
      target fewer needless warnings on a new blind set
- [ ] **Company names**: store them with each passage, so "Larkspur's revenue" is not refused
- [ ] **Second source**: compare figures with SEC filings to decide which of two values is true
- [ ] **Verifier on full sentences**: train on sentence-style claims; label a test sample by hand

## Done
- [x] Web app that runs the engine in the browser
- [x] Guidance tracker: promises against results, and revisions
- [x] Market study on 1,155 real calls, planned in public before it ran
- [x] Speaker-aware parsing, chunking, search, citations, API, CLI, Docker, CI with Postgres
- [x] Safety evaluation with two blind sets, saved answers and a CI regression gate
- [x] Quarantine, figure check, conflict warning, loose-match warning, citation check
- [x] Figure verifier trained on real earnings calls
- [x] Retrieval benchmark on real filings, trained reranker
- [x] Faster, thread-safe in-memory index

## Left out
Streaming answers, caching and user accounts. They add surface, not evidence.

## Changelog
- 2026-12-19: web app, guidance tracker, market study
- 2026-12-19: blind evaluation and redesign; verifier, reranker and benchmarks on real data; index
  70 times faster at 100,000 passages; fixes for wrong headline answers, a parser hang, spoofed
  speakers and lost updates under concurrent use
- 2026-12-19: first evaluation harness, figure check and injection quarantine
- 2026-10-09: v0.1.0, first public version
