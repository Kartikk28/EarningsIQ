"""Download the calls and prices, pinned by commit and checksum. Nothing is committed here."""

from __future__ import annotations

import hashlib
import subprocess
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "external"
CALLS = DATA / "maec"
PRICES = DATA / "all_stocks_5yr.csv"
MAEC_REPO = (
    "https://github.com/Earnings-Call-Dataset/MAEC-A-Multimodal-Aligned-Earnings-"
    "Conference-Call-Dataset-for-Financial-Risk-Prediction.git"
)
MAEC_COMMIT = "65a109f5b1a8cb4c96e8337b749ce3db41f2c210"
PRICES_URL = "https://raw.githubusercontent.com/plotly/datasets/0c447c47b757ad74edecab31f0d72f849d2e67c2/all_stocks_5yr.csv"
PRICES_SHA256 = "6aea253cd19de60b568143991aaf1fa482456565c389205658d236e595e716cf"


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    if not CALLS.exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", MAEC_REPO, str(CALLS)], check=True)
    head = subprocess.run(
        ["git", "-C", str(CALLS), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    if head != MAEC_COMMIT:
        raise SystemExit(f"MAEC has changed: expected {MAEC_COMMIT}, got {head}")
    if not PRICES.exists():
        with urllib.request.urlopen(PRICES_URL) as response:
            PRICES.write_bytes(response.read())
    digest = hashlib.sha256(PRICES.read_bytes()).hexdigest()
    if digest != PRICES_SHA256:
        raise SystemExit(f"Price file does not match its checksum: {digest}")
    print(f"Ready: {CALLS} and {PRICES}")


if __name__ == "__main__":
    main()
