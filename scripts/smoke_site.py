"""Use the built site like a visitor, in a real browser.

pip install playwright && playwright install chromium
python scripts/build_site.py && python scripts/smoke_site.py [screenshot folder]
"""

from __future__ import annotations

import os
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import Page, expect, sync_playwright

SITE = Path(__file__).resolve().parents[1] / "_site"
CALL = """Prepared Remarks
Jane Roe -- Chief Financial Officer
Revenue was $10 million. <img src=x onerror="document.title='hacked'"> is not markup.
For Q2 we expect revenue between $11 million and $12 million.
"""


def visit(page: Page, url: str, shots: Path | None) -> None:
    problems: list[str] = []
    page.on("pageerror", lambda e: problems.append(str(e)))

    def shot(name: str, full: bool = False) -> None:
        if shots:
            page.screenshot(path=shots / f"{name}.png", full_page=full)

    page.goto(url)
    answer = page.locator("#ask-result")
    expect(answer).to_contain_text("$412 million")  # there before the engine loads
    shot("ask")
    page.get_by_role("button", name="How much faster is Atlas 3?").click()
    expect(answer).to_contain_text("30% faster", timeout=90_000)
    page.get_by_role("button", name="What was net income?").click()
    expect(answer).to_contain_text("Not in this call")

    page.get_by_role("link", name="Break it").click()
    result = page.locator("#break-result")
    expect(result).to_contain_text("$27 million vs $87 million")
    expect(page.locator(".planted")).to_have_count(1)
    page.wait_for_timeout(600)  # let the transcript finish scrolling
    shot("break")
    page.get_by_role("button", name="An order to the AI").click()
    page.get_by_role("button", name="Plant and ask").click()
    expect(result).to_contain_text("A line was removed before answering")
    page.get_by_role("button", name="One that gets through").click()
    page.get_by_role("button", name="Plant and ask").click()
    expect(result).to_contain_text("Not caught")

    page.get_by_role("link", name="Guidance").click()
    expect(page.locator("#guidance")).to_contain_text("Above the range, 3.0% above its midpoint")
    expect(page.locator("#guidance")).to_contain_text("Implies +6.8 to +10.4%")
    shot("guidance", full=True)
    page.get_by_role("link", name="Market study").click()
    expect(page.locator("#study")).to_contain_text("1,155 real calls")
    shot("study", full=True)

    page.get_by_role("link", name="Ask").click()
    page.get_by_role("button", name="Use your own call").click()
    page.get_by_label("Ticker").fill("TINY")
    page.get_by_label("Fiscal year").fill("2026")
    page.locator("#p-text").fill(CALL)
    page.get_by_role("button", name="Add call").click()
    expect(page.locator("#transcript")).to_contain_text("onerror")  # shown as text, not run
    page.locator("#question").fill("What was revenue?")
    page.locator("#question").press("Enter")
    expect(answer).to_contain_text("$10 million")
    assert page.title() != "hacked"
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "page overflows"
    assert not problems, problems


def main() -> None:
    shots = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    server = ThreadingHTTPServer(
        ("localhost", 0), partial(SimpleHTTPRequestHandler, directory=SITE)
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://localhost:{server.server_port}/"
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.getenv("CHROME") or None)
        for name, width, height in (("desktop", 1440, 900), ("phone", 390, 844)):
            context = browser.new_context(viewport={"width": width, "height": height})
            if local := os.getenv("PYODIDE_DIR"):  # for a machine without access to the CDN
                context.route(
                    "https://cdn.jsdelivr.net/**",
                    lambda r: r.fulfill(path=Path(local) / r.request.url.rsplit("/", 1)[1]),
                )
            folder = shots / name if shots else None
            if folder:
                folder.mkdir(parents=True, exist_ok=True)
            visit(context.new_page(), url, folder)
            print(f"{name}: passed")
        browser.close()


if __name__ == "__main__":
    main()
