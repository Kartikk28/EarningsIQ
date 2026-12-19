"""Download the training data for the figure verifier into data/external/ (git-ignored).

Both sources are pinned to a commit and checked against a SHA-256, so a changed file
stops the run. ECTSum is third-party transcript text: use it locally, never commit it.

    python scripts/fetch_verifier_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "data" / "external"

ECTSUM_REPO = "https://github.com/rajdeep345/ECTSum.git"
ECTSUM_COMMIT = "6909f1fc543104c1c60cf9de63e799f6620d1b0a"
# Hash of the sorted "<file sha256>  <path>" lines, see manifest_sha256.
ECTSUM_SHA256 = "bbc20292ce4d31c698d4d6a7ed32b6d60a6d64efc43637440ddc5f816958abcb"

TATQA_COMMIT = "870accc41953dcde885aabeb963d94aabdc0fbc3"
TATQA_URL = (
    f"https://raw.githubusercontent.com/NExTplusplus/TAT-QA/{TATQA_COMMIT}/dataset_raw/{{name}}"
)
TATQA_SHA256 = {
    "tatqa_dataset_train.json": "2df6e722cdbaaa37efcbfb280f5c9a15be29a6ec18f618ef936fe63cc6d07c69",
}


def manifest_sha256(folder: Path) -> str:
    """One hash over every file's path and content under ``folder``."""
    lines = []
    for path in folder.rglob("*"):
        if path.is_symlink():
            raise SystemExit(f"Unexpected symlink in download: {path}")
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(f"{digest}  {path.relative_to(folder).as_posix()}")
    return hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()


def _check(name: str, actual: str, expected: str) -> None:
    if actual != expected:
        raise SystemExit(f"{name}: SHA-256 is {actual}, expected {expected}. Nothing was kept.")


def fetch_ectsum(target: Path) -> None:
    if target.exists():
        _check("ECTSum (existing copy)", manifest_sha256(target), ECTSUM_SHA256)
        return
    with tempfile.TemporaryDirectory() as tmp:

        def git(*args: str) -> None:
            subprocess.run(["git", "-C", tmp, *args], check=True)

        git("init", "--quiet")
        git("fetch", "--quiet", "--depth", "1", ECTSUM_REPO, ECTSUM_COMMIT)
        git("checkout", "--quiet", "FETCH_HEAD", "--", "data/final")
        source = Path(tmp) / "data" / "final"
        _check("ECTSum", manifest_sha256(source), ECTSUM_SHA256)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, target)


def fetch_tatqa(target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name, expected in TATQA_SHA256.items():
        path = target / name
        if path.exists():
            _check(f"{name} (existing copy)", _sha256(path.read_bytes()), expected)
            continue
        with urllib.request.urlopen(TATQA_URL.format(name=name), timeout=60) as response:
            content = response.read()
        _check(name, _sha256(content), expected)
        path.write_bytes(content)


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR)
    out: Path = parser.parse_args().out
    fetch_tatqa(out / "tatqa")
    fetch_ectsum(out / "ectsum")
    print(f"Verified and saved to {out}")


if __name__ == "__main__":
    main()
