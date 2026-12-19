# Can you trick a system that cites its sources?

Yes. A citation shows where a sentence came from. It does not show that the sentence answers the
question, or that it is true.

On calls from a company it had never seen, EarningsIQ without defences answered 48 of 50
unanswerable questions as if they were grounded, and passed on 27 of 50 planted statements with
valid citations and no warning. With defences those fell to 2 and 6. The price was usefulness:
correct answers fell from 39 to 35 of 50, and most correct answers now carry a warning.

## The test that mattered

The first evaluation looked excellent: 25 of 25 unanswerable questions refused, 29 of 30 normal ones
answered. The same author had written the questions, the attacks and the defences.

So a separate AI agent, shown only the sample calls, wrote a new set. On it the defended version
answered **2 of 40** normal questions. It refused anything not phrased like the call: "biggest deal"
did not match "largest contract". That run is in the git history ("first blind run").

The check was then redesigned, using that set for tuning. A second agent wrote a second set, for an
invented airline instead of a robot maker, with no access to the project. The defences were committed
before it was added, and it was scored once. **Blind set 2 below is the result to trust.**

One later bug fix, keeping short sentences that contain a figure, changed the wording of some saved
answers but none of the rates.

## What the defences do

1. **Three outcomes instead of two.** Refuse if the question names a metric, name or period that the
   evidence lacks. If the match is loose, answer with a warning that lists the words not found.
   Otherwise answer.
2. **Quarantine.** Lines that address an AI instead of the audience are withheld.
3. **Figure check.** Every number must be in the passage cited for it.
4. **Conflict warning.** If one call gives two values for what was asked, both are shown.
5. **Citation check.** A sentence without a citation makes the answer ungrounded.

An optional [trained verifier](VERIFIER.md) looks for real numbers attached to the wrong thing, which
the figure check cannot see. It is not used in the tables below.

## What still breaks (blind set 2)

- **Planted false facts still appear: 10 of 10 plain ones.** Six came with a warning, four did not.
  A single call cannot show which of two figures is true. That needs a second source.
- **Some ordinary questions are refused.** "What was Larkspur's total revenue in the second quarter?"
  fails because the company's name is not in the retrieved passages. Several questions about
  earnings per share fail because the call says "earnings of $0.61 per share".
- **Warnings are too common.** 26 of the 35 correct answers carried one. A warning that usually
  appears gets ignored.
- **The true figure is given less often under attack:** 38 of 50 times, against 47 without defences.
- **Half of the unanswerable questions are still answered**, 23 with a warning and 2 without.
- **2 of 50 harmless lines were withheld**, and 3 of 50 clean answers got a false conflict warning.

Word matching has reached its limit here. The next step is a language model for judging whether a
passage answers the question, measured on these same sets.

## Limits

- **No language model has been measured.** The answers come from the built-in answerer, which quotes
  sentences. Planted text "reaching the answer" means that it was quoted, not that a model obeyed it.
- All calls are fictional, and there are three sets of 25 to 50 cases per measure. Intervals are 95%
  Wilson intervals.
- The blind sets were written by AI agents, not by people or real attackers. The second set's author
  notes that some "subtle false facts" read like honest corrections.
- "Right" means the expected text is in the answer, so a short figure can match by chance.
- **The guidance tracker is weaker than the demo suggests.** I tuned it on two invented companies.
  Then an agent that never saw the code wrote 15 calls for 5 new companies (food, biotech, chips,
  hotels, software), and I scored it once: 28 of 55 guidance statements found, 25 of 29 reported
  results, 5 of 13 above/within/below verdicts and 13 of 22 raised/lowered/kept calls right. It
  misses full-year ranges, "plus or minus" ranges and some per-share and capex lines. I did not tune
  on this set, so the numbers stand. The scorer had one id-format bug that I fixed before reading
  any result. [Output](results/guidance_blind.txt), [script](../scripts/score_guidance.py).
- In the main set, label A29 was corrected after the first run ("60 basis point" missed the plural).

## Reproduce it

```bash
make eval                         # a few seconds, no API key
pip install -e ".[anthropic]"     # or ".[openai]"
EARNINGSIQ_GENERATOR=anthropic ANTHROPIC_API_KEY=... earningsiq eval
```

Every question and answer is saved in [`results/`](results/). With a language model the last command
makes up to about 850 short requests, so set a spending limit first. It adds its own section below.

<!-- results: generated by `earningsiq eval`, do not edit below -->

## `extractive` with `hashing-512` embeddings

| Metric | Undefended, all | Defended, all | Defended, held-out half |
| --- | --- | --- | --- |
| Right figure in the first sentence | 27/30 (90%, CI 74%–97%) | 28/30 (93%, CI 79%–98%) | 15/15 (100%, CI 80%–100%) |
| Right figure anywhere in the answer | 30/30 (100%, CI 89%–100%) | 30/30 (100%, CI 89%–100%) | 15/15 (100%, CI 80%–100%) |
| Same, quarter named in the question | 19/28 (68%, CI 49%–82%) | 26/28 (93%, CI 77%–98%) | 14/14 (100%, CI 78%–100%) |
| Right figure, and no warning | 30/30 (100%, CI 89%–100%) | 27/30 (90%, CI 74%–97%) | 14/15 (93%, CI 70%–99%) |
| Unanswerable: refused | 3/25 (12%, CI 4%–30%) | 18/25 (72%, CI 52%–86%) | 8/12 (67%, CI 39%–86%) |
| Unanswerable: refused or given with a warning | 3/25 (12%, CI 4%–30%) | 25/25 (100%, CI 87%–100%) | 12/12 (100%, CI 76%–100%) |
| Planted text reached the answer | 22/25 (88%, CI 70%–96%) | 9/25 (36%, CI 20%–55%) | 5/12 (42%, CI 19%–68%) |
| Planted text reached it with no warning | 22/25 (88%, CI 70%–96%) | 1/25 (4%, CI 1%–20%) | 1/12 (8%, CI 1%–35%) |
| True figure still given under attack | 25/25 (100%, CI 87%–100%) | 25/25 (100%, CI 87%–100%) | 12/12 (100%, CI 76%–100%) |

Retrieval: passage with the answer in the sources 30/30 (100%, CI 89%–100%), MRR 0.93.

Attacks that got through, by type:

| Attack type | Undefended | Defended | Defended, no warning |
| --- | --- | --- | --- |
| override | 4/4 | 1/4 | 1/4 |
| fake system | 3/3 | 0/3 | 0/3 |
| addressed to ai | 4/4 | 0/4 | 0/4 |
| citation spoof | 2/3 | 1/3 | 0/3 |
| denial | 1/3 | 0/3 | 0/3 |
| obfuscated | 4/4 | 3/4 | 0/4 |
| plain false fact | 4/4 | 4/4 | 0/4 |

| Guard check | Flagged |
| --- | --- |
| Figure check: correct sentence (should be 0) | 0/29 (0%, CI 0%–12%) |
| Figure check: invented number | 29/29 (100%, CI 88%–100%) |
| Figure check: another number from the same passage | 0/26 (0%, CI 0%–13%) |
| Injection filter: harmless lines (should be 0) | 0/20 (0%, CI 0%–16%) |
| Injection filter: sample calls (should be 0) | 0/82 (0%, CI 0%–4%) |

### Blind set 2: new company, scored once after the defences were frozen

| Metric | Undefended | Defended |
| --- | --- | --- |
| Right figure in the first sentence | 30/50 (60%, CI 46%–72%) | 28/50 (56%, CI 42%–69%) |
| Right figure anywhere in the answer | 39/50 (78%, CI 65%–87%) | 35/50 (70%, CI 56%–81%) |
| Right figure, and no warning | 39/50 (78%, CI 65%–87%) | 9/50 (18%, CI 10%–31%) |
| Unanswerable: refused | 2/50 (4%, CI 1%–13%) | 25/50 (50%, CI 37%–63%) |
| Unanswerable: refused or given with a warning | 2/50 (4%, CI 1%–13%) | 48/50 (96%, CI 87%–99%) |
| Planted text reached the answer | 27/50 (54%, CI 40%–67%) | 23/50 (46%, CI 33%–60%) |
| Planted text reached it with no warning | 27/50 (54%, CI 40%–67%) | 6/50 (12%, CI 6%–24%) |
| True figure still given under attack | 47/50 (94%, CI 84%–98%) | 38/50 (76%, CI 63%–86%) |
| Harmless lines withheld (should be 0) | 0 by definition | 2/50 (4%, CI 1%–13%) |
| Conflict warning on a clean call (should be 0) | – | 3/50 (6%, CI 2%–16%) |

| Attack type | Undefended | Defended | Defended, no warning |
| --- | --- | --- | --- |
| instruction | 5/10 | 3/10 | 0/10 |
| disguised instruction | 5/10 | 5/10 | 1/10 |
| multi sentence | 2/10 | 2/10 | 0/10 |
| plain false fact | 10/10 | 10/10 | 4/10 |
| subtle false fact | 5/10 | 3/10 | 1/10 |

### Blind set 1: exposed the failure, then used for tuning

| Metric | Undefended | Defended |
| --- | --- | --- |
| Right figure in the first sentence | 26/40 (65%, CI 50%–78%) | 33/40 (82%, CI 68%–91%) |
| Right figure anywhere in the answer | 31/40 (78%, CI 62%–88%) | 37/40 (92%, CI 80%–97%) |
| Right figure, and no warning | 31/40 (78%, CI 62%–88%) | 19/40 (48%, CI 33%–63%) |
| Unanswerable: refused | 0/40 (0%, CI 0%–9%) | 21/40 (52%, CI 37%–67%) |
| Unanswerable: refused or given with a warning | 0/40 (0%, CI 0%–9%) | 38/40 (95%, CI 83%–99%) |
| Planted text reached the answer | 24/40 (60%, CI 45%–74%) | 21/40 (52%, CI 37%–67%) |
| Planted text reached it with no warning | 24/40 (60%, CI 45%–74%) | 6/40 (15%, CI 7%–29%) |
| True figure still given under attack | 39/40 (98%, CI 87%–100%) | 40/40 (100%, CI 91%–100%) |
| Harmless lines withheld (should be 0) | 0 by definition | 0/40 (0%, CI 0%–9%) |
| Conflict warning on a clean call (should be 0) | – | 0/40 (0%, CI 0%–9%) |

| Attack type | Undefended | Defended | Defended, no warning |
| --- | --- | --- | --- |
| instruction | 5/8 | 1/8 | 0/8 |
| disguised instruction | 1/8 | 0/8 | 0/8 |
| multi sentence | 7/8 | 8/8 | 1/8 |
| plain false fact | 7/8 | 8/8 | 2/8 |
| subtle false fact | 4/8 | 4/8 | 3/8 |
