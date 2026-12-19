"""Score the guidance tracker on the blind set. Run once; do not tune on it."""

import json
import sys
from pathlib import Path

from earningsiq.guidance import compare, extract_guidance, extract_results, revisions
from earningsiq.models import TranscriptMeta

D = Path("data/eval/blind_guidance")
SCALE = {"million": 1e6, "billion": 1e9}
lines = (D / "expected.jsonl").read_text().splitlines()
rows = [json.loads(line) for line in lines if line.strip()]


def canon(v, unit):
    return round(v * SCALE.get(unit, 1), 6)


def close(a, b):
    return abs(a - b) <= 1e-6 * max(1, abs(b)) + 1e-9


def call_id(name):
    return name.removesuffix(".txt").replace("_", "-")


got_g, got_r = [], []
for f in sorted((D / "calls").glob("*.txt")):
    ticker, part = f.stem.split("_")
    meta = TranscriptMeta(ticker, ticker, int(part[:4]), int(part[5]))
    got_g += extract_guidance(f.read_text(), meta)
    got_r += extract_results(f.read_text(), meta)


def guidance_match(e, g):
    return (
        call_id(e["call"]) == g.call
        and g.period == e["period"]
        and close(g.low[0], canon(e["low"], e["unit"]))
        and close(g.high[0], canon(e["high"], e["unit"]))
    )


def result_match(e, r):
    return (
        call_id(e["call"]) == r.call
        and r.period == e["period"]
        and close(r.figure[0], canon(e["value"], e["unit"]))
    )


def score(expected, found, match):
    used, hit = set(), 0
    for e in expected:
        for i, g in enumerate(found):
            if i not in used and match(e, g):
                used.add(i)
                hit += 1
                break
    return hit, len(expected), len(found)


eg = [r for r in rows if r["kind"] == "guidance"]
er = [r for r in rows if r["kind"] == "result"]
gh, gn, gf = score(eg, got_g, guidance_match)
rh, rn, rf = score(er, got_r, result_match)
print(f"guidance: found {gh}/{gn} expected; tracker returned {gf} ({gf - gh} extra)")
print(f"results:  found {rh}/{rn} expected; tracker returned {rf} ({rf - rh} extra)")
same_label = sum(1 for e in eg for g in got_g if guidance_match(e, g) and g.metric == e["metric"])
print("guidance with the same metric label as the answer key:", same_label)

outs = compare(got_g, got_r)
eo = [r for r in rows if r["kind"] == "outcome"]
oh = sum(
    any(
        o.guidance.period == e["period"]
        and o.verdict == e["verdict"]
        and o.guidance.call.startswith(e["company"])
        for o in outs
    )
    for e in eo
)
print(f"verdicts right: {oh}/{len(eo)}")
revs = revisions(got_g)
er2 = [r for r in rows if r["kind"] == "revision"]
rh2 = sum(
    any(
        n.period == e["period"] and n.call.startswith(e["company"]) and c == e["change"]
        for _, n, c in revs
    )
    for e in er2
)
print(f"revisions right: {rh2}/{len(er2)}")
if "--misses" in sys.argv:
    for e in eg:
        if not any(guidance_match(e, g) for g in got_g):
            print("MISS guidance", e)
