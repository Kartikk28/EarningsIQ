# EarningsIQ

**Try it in your browser: [kartikk28.github.io/EarningsIQ](https://kartikk28.github.io/EarningsIQ/)**. Nothing to install; it runs on your own machine.

Four times a year, most big public companies hold a call to explain their results. This project reads
those calls, answers questions about them, and tells you when not to trust the answer.

![A false line planted in a transcript. Both versions quote it with a citation, but only one warns that the call gives two different numbers.](docs/img/break-it.png)

I started with a normal "chat with your documents" app that cited its sources. Then I planted a fake
number in a transcript. The app quoted it back to me, with a perfect citation. So the project became
about catching that.

## Run it

```bash
pip install -e .
python scripts/build_site.py --serve   # then open http://localhost:8080
```

The whole engine runs inside the browser tab. There is no server and no API key, and a transcript
you paste never leaves your machine.

## What it does

**Ask.** Every answer is a quote, linked to the person who said it.

**Break it.** Write a lie, drop it into the transcript, and watch which checks catch it. One of the
examples gets through. I left it in.

**Guidance.** On each call, executives say what they expect next. This lines up each promise with
what happened a quarter later, and shows when they quietly changed it. It works on the sample calls
I built it on, and only partly on companies it hasn't seen: on 15 new calls it found 28 of 55
guidance statements and 25 of 29 reported results (see [Limits](docs/RESULTS.md#limits)).

![Guidance ranges compared with results](docs/img/guidance.png)

**Market study.** I wanted to know if the words on a call predict the stock. I wrote the plan and
committed it before running anything, then tested it on 1,155 real calls from S&P 500 companies.
They don't, at least not by counting words. A stock's own history explains 54% of how much it will
move over the next month, and adding the transcript doesn't improve that.
[Plan](research/PLAN.md), [numbers](docs/research/event_study.json).

## The mistake I learned the most from

My first version of the checks scored 29 out of 30. I had written the questions myself.

Then I had a separate AI agent write questions without showing it my code. The score was 2 out
of 40. The checks refused anything that wasn't worded exactly like the call.

I rebuilt them and tested once on a company they had never seen:

| Out of 50 | Without checks | With checks |
| --- | --- | --- |
| Questions the call can't answer, answered with no warning | 48 | 2 |
| Planted lines shown with no warning | 27 | 6 |
| Normal questions answered correctly | 39 | 35 |

It's safer, but it isn't free. It gets four fewer normal questions right, and it warns too often: 26 of
those 35 correct answers carry a warning. [Everything that still breaks](docs/RESULTS.md).

## Other things in here

- A model that spots a real number attached to the wrong thing, trained on real calls. It catches 64%
  of them and wrongly flags 6.7% of good ones. [How](docs/VERIFIER.md)
- A search ranker, tested on 1,147 questions about real annual reports. The evidence shows up in
  the top six 61% of the time, up from 49%. [How](docs/BENCHMARKS.md)
- A search index that went from 1.4 seconds to 21 milliseconds on 100,000 passages.
- A REST API with Postgres: `docker compose up --build`, then http://localhost:8000/docs. It has no
  login, so don't expose it as it is.

## What it can't do yet

- The answers are quotes. I haven't measured Claude or ChatGPT on it yet, only built the hooks.
- When a call gives two numbers, it can't tell you which is true. That needs a second source, such
  as the company's SEC filing.
- The calls in the app are made up. The studies use real ones, which I don't republish.

Next steps are in [ROADMAP.md](ROADMAP.md).

## Working on it

```bash
pip install -e ".[dev]"
make test
make eval                        # rerun the safety tests
python -m research.fetch && pip install -e ".[research]" && python -m research.event_study
```

Settings are in [`.env.example`](.env.example). MIT licence.

Data: call transcripts from [MAEC](https://github.com/Earnings-Call-Dataset/MAEC-A-Multimodal-Aligned-Earnings-Conference-Call-Dataset-for-Financial-Risk-Prediction)
(Li et al., 2020, CC BY-SA 4.0). Fonts are Libre Franklin and Newsreader, both under the SIL Open
Font License.
