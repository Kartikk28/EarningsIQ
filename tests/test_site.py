import json
import subprocess
import sys
import zipfile

import pytest

from scripts.build_site import build


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    out = tmp_path_factory.mktemp("site") / "_site"
    build(out)
    return out


def test_engine_bundle_runs_with_only_numpy(site, tmp_path):
    """The browser has no FastAPI or pydantic, so the bundle must not need them."""
    with zipfile.ZipFile(site / "engine.zip") as bundle:
        bundle.extractall(tmp_path)
    code = (
        "import sys; sys.modules.update(dict.fromkeys(['fastapi', 'pydantic', 'uvicorn']));"
        f"sys.path.insert(0, {str(tmp_path)!r}); import bridge; print(bridge.__file__)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert str(tmp_path) in done.stdout


def test_first_view_comes_from_the_engine(site):
    start = json.loads((site / "start.json").read_text())
    assert start["first"]["answer"]["text"].startswith("Total revenue for Q3 was $412 million")
    assert "$87 million" in start["attack"]["plain"]["text"]
    assert start["attack"]["checked"]["conflicts"]
    revenue = start["guidance"]["ACME"]["promises"][0]
    assert (revenue["verdict"], revenue["actual_text"]) == ("above", "$412 million")


def test_real_transcripts_are_not_published(site):
    start = json.loads((site / "start.json").read_text())
    assert {c["ticker"] for c in start["calls"]} == {"ACME", "LKSP"}  # both invented
