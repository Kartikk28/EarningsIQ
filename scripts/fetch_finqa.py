"""Download the FinQA dataset (MIT, https://github.com/czyssrs/FinQA) into data/finqa/.

About 104 MB. Files come from one pinned commit and are checked against SHA-256 hashes.
The data is git-ignored and is not part of this repository.

    python scripts/fetch_finqa.py
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

COMMIT = "0f16e2867befa6840783e58be38c9efb9229d742"
BASE = f"https://raw.githubusercontent.com/czyssrs/FinQA/{COMMIT}"
FILES = {
    "LICENSE": "92c0e67bd762c15c07ba60de09558338315a8ebf99aac4f51f487179809ac087",
    "dataset/train.json": "49f237eb9779b569473b26b08048867d04635a7cc39ad6a7a5664c55bb428db6",
    "dataset/dev.json": "a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51",
    "dataset/test.json": "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc",
}
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data" / "finqa"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(directory: Path = DEFAULT_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        target = directory / Path(name).name
        if target.is_file() and sha256(target) == expected:
            print(f"ok        {target}")
            continue
        partial = target.with_suffix(".part")
        with urllib.request.urlopen(f"{BASE}/{name}", timeout=120) as resp:
            with partial.open("wb") as out:
                shutil.copyfileobj(resp, out)
        actual = sha256(partial)
        if actual != expected:
            partial.unlink()
            raise SystemExit(f"{name}: SHA-256 is {actual}, expected {expected}")
        partial.replace(target)
        print(f"fetched   {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download FinQA at a pinned commit")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    fetch(parser.parse_args().dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
