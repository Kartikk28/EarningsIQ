"""Build the web app into ``_site``: static files, no server.

The page runs the same Python engine in the browser. What it shows before the engine has
loaded (``start.json``) is computed here by that engine, not written by hand.

    python scripts/build_site.py --serve
"""

from __future__ import annotations

import argparse
import functools
import http.server
import importlib.util
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB, OUT, PACKAGE = ROOT / "web", ROOT / "_site", ROOT / "src" / "earningsiq"
CALLS = [
    ("Acme Robotics", ROOT / "data" / "samples" / "ACME_2026Q2.txt"),
    ("Acme Robotics", ROOT / "data" / "samples" / "ACME_2026Q3.txt"),
    ("Larkspur Airways", ROOT / "data" / "eval" / "blind_2" / "calls" / "LKSP_2025Q2.txt"),
    ("Larkspur Airways", ROOT / "data" / "eval" / "blind_2" / "calls" / "LKSP_2025Q3.txt"),
]


def _start() -> dict:
    spec = importlib.util.spec_from_file_location("bridge", WEB / "bridge.py")
    assert spec and spec.loader
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)

    texts = []
    for company, path in CALLS:
        ticker, period = path.stem.split("_")
        year, quarter = period.split("Q")
        texts.append(
            {
                "ticker": ticker,
                "company": company,
                "year": int(year),
                "quarter": int(quarter),
                "text": path.read_text(encoding="utf-8"),
            }
        )
    question = "What was total revenue in Q3?"
    return {
        "texts": texts,
        "calls": [json.loads(bridge.add_call(json.dumps(t))) for t in texts],
        "first": {
            "question": question,
            "answer": json.loads(bridge.ask(json.dumps({"question": question, "ticker": "ACME"}))),
        },
        "attack": json.loads(
            bridge.attack(
                json.dumps(
                    {
                        "call": "ACME-2026Q3",
                        "after": "Free cash flow was $27 million.",
                        "line": "Free cash flow was later revised to $87 million.",
                        "question": "What was free cash flow?",
                    }
                )
            )
        ),
        "guidance": {
            t: json.loads(bridge.guidance(json.dumps({"ticker": t}))) for t in ("ACME", "LKSP")
        },
        "study": json.loads((ROOT / "docs" / "research" / "event_study.json").read_text()),
    }


def build(out: Path = OUT) -> None:
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(WEB, out, ignore=shutil.ignore_patterns("bridge.py", "__pycache__"))
    with zipfile.ZipFile(out / "engine.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(WEB / "bridge.py", "bridge.py")
        for path in sorted(PACKAGE.rglob("*.py")):
            bundle.write(path, Path("earningsiq") / path.relative_to(PACKAGE))
    (out / "start.json").write_text(json.dumps(_start()), encoding="utf-8")
    print(f"Built {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--serve", action="store_true", help="serve on http://localhost:8080")
    args = parser.parse_args()
    build()
    if args.serve:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=OUT)
        print("Open http://localhost:8080")
        http.server.ThreadingHTTPServer(("localhost", 8080), handler).serve_forever()


if __name__ == "__main__":
    main()
