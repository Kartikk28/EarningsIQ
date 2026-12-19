# Figure verifier

An optional learned check for one specific error: a number that is really in the cited passage but
belongs to something else.

> Passage: "Total revenue was $412 million. Operating income was $39 million."
> Answer: "Operating income was $412 million. [1]"

The figure check in `guards.py` accepts this, because $412 million is in the passage. The verifier
asks whether another number in the passage fits the sentence better.

On earnings calls from 116 companies it had not seen, it catches **64% of wrong figures** (95% CI
61–67%) and wrongly flags **6.7% of correct ones** (4.4–9.1%). A word-overlap rule with no training
catches 33% at about the same false-flag rate.

## How it works

1. Mask the number in the answer sentence. The model never sees its value.
2. Take every figure of the same type (percent, basis points, dollars, scaled, plain) in the cited
   passage as a candidate. Other figures in the same sentence are left out, so the two ends of a
   range do not compete.
3. Describe each candidate with 49 features: how many of the sentence's words are nearby, weighted
   by rarity; whether the nearest years match; its type and position; the words beside it.
4. A LightGBM ranking model scores the candidates. If the claimed figure scores below the best other
   candidate by more than a fixed threshold, it is flagged.

Because the number is masked, a right and a wrong figure come with exactly the same claim. The model
cannot learn which claims "sound wrong".

## Data

**Training and testing: [ECTSum](https://github.com/rajdeep345/ECTSum)**, 2,425 real earnings calls
with short summary bullets. A bullet's figure is matched to a transcript only if it occurs in
exactly one sentence, and the passage is five sentences around it. Shared words play no part in the
matching, so the labels do not favour a word-overlap method.

**Transfer test: [TAT-QA](https://github.com/NExTplusplus/TAT-QA)** (data under CC BY 4.0),
questions about company filings whose answer is one figure in a paragraph.

| Split | Claims | Calls | Companies |
| --- | --- | --- | --- |
| Train | 3,944 | 1,456 | 447 |
| Validation (choices and thresholds) | 856 | 322 | 112 |
| Test | 706 | 249 | 116 |
| TAT-QA train | 657 | – | – |

No company is in more than one ECTSum split. An earlier feasibility study scored models on ECTSum's
own validation and test folders, so every company in those folders was kept out of this test set. The
feasibility models were trained on some calls from the test companies but were never scored on them,
and those models were discarded. The test set was scored once, after the code and thresholds were
fixed.

### Why no data or weights are committed

The ECTSum repository is GPL-3.0, and it contains transcripts and summaries written by third parties
whose terms it does not state. It is unclear whether that text, or a model derived from it, can be
redistributed. So neither is in this repository. The scripts download the data from a pinned commit,
check its SHA-256 and train on your machine. The examples on this page are invented.

## Results

Test set, 706 claims, about 3.5 wrong candidates each. Thresholds were set on validation to flag 5%
(strict) and 10% (loose) of correct figures. Brackets are 95% intervals from resampling whole calls.

| Method | AUROC | Right figure ranked first | Strict: caught | Strict: false flags | Loose: caught | Loose: false flags |
| --- | --- | --- | --- | --- | --- | --- |
| Presence check (current) | – | – | 0% by design | 0% | 0% | 0% |
| Random | 0.489 | 29% | 5% | 5.5% | 11% | 11.9% |
| Word overlap, no training | 0.820 | 64% (61–68) | 33% (29–36) | 6.5% | 50% (47–53) | 12.8% |
| Logistic regression | 0.887 | 71% (67–75) | 57% (54–60) | 6.2% | 70% (67–73) | 11.6% |
| **LightGBM** | **0.909** | **75% (71–80)** | **64% (61–67)** | **6.7% (4.4–9.1)** | **74% (72–77)** | **10.5% (7.7–13.4)** |
| LightGBM, claim hidden | 0.684 | 48% | 17% | 5.8% | 28% | 12.5% |
| LightGBM, trained on TAT-QA only | 0.809 | 59% (55–64) | 38% (35–41) | 5.4% | 47% (44–50) | 9.5% |

LightGBM catches 31 points more than word overlap at the strict threshold (CI 27–35).

What this shows:

- **Training on filings does not transfer well.** The TAT-QA model is close to the untrained
  overlap rule. It also has six times less training data, so the two effects are mixed.
- **Most of the gain is in the features.** Logistic regression on the same features gets most of the
  way.
- **There is some signal without the claim** (48% ranked first, random is 29%). Summaries tend to
  quote a passage's headline figure. The model inherits that habit; see below.

Removing one feature group at a time:

| Removed | AUROC | Right figure ranked first | Strict: caught |
| --- | --- | --- | --- |
| Nothing | 0.909 | 75% | 64% |
| Word overlap | 0.725 | 51% | 24% |
| Position and type | 0.898 | 73% | 59% |
| Years and "respectively" | 0.907 | 75% | 65% |
| Claim cues ("per share", "expects") | 0.905 | 75% | 65% |

The last two groups do not help here. They were kept because the design was fixed before the test
run.

All numbers are in [`verifier/results.json`](verifier/results.json).

### On the fictional Acme calls

These are small checks, and the second was looked at during development.

- The repository's swapped-number test: 14 of 26 flagged at the strict threshold. In 5 of the 26 the
  swapped figure has no rival of its type, so it is not judged. No correct sentence was flagged (0
  of 29).
- 16 reworded sentences, half with a wrong number: the strict threshold flagged 2 of 8 wrong and 0
  of 8 right. The loose threshold flagged the same 2 wrong ones and 3 right ones.

The second result is much worse than the test set. Answers written as ordinary sentences are harder
than the terse bullets the model was trained on.

## Known failures

- **Sentences unlike the training bullets**, as above. "Software brought in $298 million of recurring
  revenue" passes, although $298 million was hardware.
- **Prior-year and prior-guidance figures.** The model leans towards headline numbers, so a correct
  "a year ago it shipped 2,200 units" is flagged at the loose threshold.
- **Wrong figures of another type**, or with no rival of the same type, are not judged.
- **All candidates wrong.** It picks the best fit in the passage. It cannot say that none fits.
- **Planted lies.** If the transcript itself is false, the figure fits its sentence perfectly.

## Limits

- **No language model's answers have been tested.** Claims here are summary bullets.
- **Labels are automatic.** The same number can describe something else. An AI assistant read 50
  random test claims with an excerpt of the passage and found 1 clearly mislabelled. No person has
  checked them.
- **False flags on the test set came out above the 5% target** (6.7%, though the interval includes
  5%).
- The intervals resample calls, not companies, so they may be slightly narrow.
- No pretrained language model was compared, because none could be downloaded where this was built.
- An early version always put the right sentence in the middle of the passage, which let the model
  guess by position. The window is now placed at random. Numbers from before that fix are not used.

## Use it

```bash
pip install -e ".[verify]"
python scripts/fetch_verifier_data.py     # TAT-QA and ECTSum into data/external/
python scripts/train_verifier.py          # about 15 seconds on one CPU core
```

This writes `models/local/figure_verifier.json`. `--final` also scores the test companies and
rewrites `docs/verifier/results.json`.

```python
from earningsiq.verify import FigureVerifier

verifier = FigureVerifier.load("models/local/figure_verifier.json")  # or (path, "loose")
verifier.misattributed_figures(answer.text, hits)  # e.g. ["$412 million"]
```

Use the strict threshold, and show the result as a warning. At this error rate it should not decide
on its own that an answer is ungrounded.
