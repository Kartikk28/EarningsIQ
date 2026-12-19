"""Score the guidance tracker on the blind set. Run once; do not tune on it."""
import json, re, sys
from pathlib import Path
from earningsiq.guidance import compare, extract_guidance, extract_results, revisions
from earningsiq.models import TranscriptMeta

D = Path("data/eval/blind_guidance")
SCALE = {"million": 1e6, "billion": 1e9}
rows = [json.loads(l) for l in (D / "expected.jsonl").read_text().splitlines() if l.strip()]

def canon(v, unit):
    return round(v * SCALE.get(unit, 1), 6)

def close(a, b):
    return abs(a - b) <= 1e-6 * max(1, abs(b)) + 1e-9

metas, texts = {}, {}
for f in sorted((D / "calls").glob("*.txt")):
    t, p = f.stem.split("_"); y, q = int(p[:4]), int(p[5])
    metas[f.name] = TranscriptMeta(t, t, y, q); texts[f.name] = f.read_text()

def period_of(r):
    return r["period"]

got_g, got_r = [], []
for name in texts:
    got_g += extract_guidance(texts[name], metas[name])
    got_r += extract_results(texts[name], metas[name])

def score(expected, found, key_e, key_f):
    exp = list(expected); hit = 0; used = set()
    for e in exp:
        for i, g in enumerate(found):
            if i not in used and key_e(e, g):
                used.add(i); hit += 1; break
    return hit, len(exp), len(found)

eg = [r for r in rows if r["kind"] == "guidance"]
er = [r for r in rows if r["kind"] == "result"]
gk = lambda e, g: e["call"].removesuffix(".txt").replace("_", "-") == g.call and g.period == e["period"] and close(g.low[0], canon(e["low"], e["unit"])) and close(g.high[0], canon(e["high"], e["unit"]))
rk = lambda e, r: e["call"].removesuffix(".txt").replace("_", "-") == r.call and r.period == e["period"] and close(r.figure[0], canon(e["value"], e["unit"]))
gh, gn, gf = score(eg, got_g, gk, None)
rh, rn, rf = score(er, got_r, rk, None)
print("calls attr sample:", got_g[0].call if got_g else None)
print(f"guidance: found {gh}/{gn} expected; tracker returned {gf} ({gf-gh} extra)")
print(f"results:  found {rh}/{rn} expected; tracker returned {rf} ({rf-rh} extra)")
mg = sum(1 for e in eg for g in got_g if gk(e, g) and g.metric == e["metric"])
print("guidance with the same metric label as the answer key:", mg)

outs = compare(got_g, got_r)
eo = [r for r in rows if r["kind"] == "outcome"]
oh = 0
for e in eo:
    ok = any(o.guidance.period == e["period"] and o.verdict == e["verdict"] and o.guidance.call.startswith(e["company"]) for o in outs)
    oh += ok
print(f"verdicts right: {oh}/{len(eo)}")
revs = revisions(got_g)
er2 = [r for r in rows if r["kind"] == "revision"]
rh2 = sum(any(n.period == e["period"] and n.call.startswith(e["company"]) and c == e["change"] for _, n, c in revs) for e in er2)
print(f"revisions right: {rh2}/{len(er2)}")
if "--misses" in sys.argv:
    for e in eg:
        if not any(gk(e, g) for g in got_g): print("MISS guidance", e)
