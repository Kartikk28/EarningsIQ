# Study plan

Written and committed before any result was computed.

**Question.** After an earnings call, does the text tell you anything about the stock that its
price history does not already tell you?

**Data.** MAEC (CC BY-SA 4.0): dated call transcripts, matched to S&P 500 daily prices
(February 2013 to February 2018). Calls without 60 days of prices before and 22 after are dropped.

**Timing.** The date of a call is known, the hour is not. A call after the close moves the price on
the next day. So nothing is measured until the close of the day after the call, when the text was
certainly public:

| Name | Days (call = 0) |
| --- | --- |
| Past volatility | -20 to -1, and -60 to -1 |
| Reaction | close of -1 to close of +1 |
| Future volatility (target 1) | +2 to +21 |
| Drift (target 2) | close of +1 to close of +6, and to +21, minus the average stock |

**Split.** By time. Fit on 2015 and 2016, with settings chosen by time-ordered cross-validation
inside those years. Test once on 2017 and later.

**Target 1, risk.** Log of future volatility.
Baseline: ridge regression on both past volatilities and the size of the reaction.
Compared with: baseline plus text features, and baseline plus TF-IDF of the whole call.
Main number: out-of-sample R² of each, and the difference from the baseline.

**Target 2, return.** Baseline: the reaction (the known drift after earnings).
Compared with: text features and TF-IDF.
Main number: rank correlation between prediction and drift. Then a long top fifth, short bottom
fifth portfolio, before and after a cost of 10 basis points per side.

**Text features.** Counted per 1,000 words, fixed in `research/text_features.py` before the run:
uncertainty, hedging, negative, positive, forward-looking, numbers, plus length.

**Uncertainty.** 95% intervals from resampling whole calendar weeks, since calls in one week share
market news.

**What would count as a finding.** The interval of the difference excludes zero. Anything else is
reported as "no evidence", with no search for a better cut.
