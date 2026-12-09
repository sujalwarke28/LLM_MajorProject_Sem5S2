"""Development helper: screenshot running pages for visual verification.

Not part of the application. Uses the locally installed Chrome via Playwright's
`channel="chrome"`, so no browser download is required.

Usage:
    python scripts/shoot.py <out_dir> <port> [page_label ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def main() -> int:
    out_dir = Path(sys.argv[1])
    port = sys.argv[2]
    labels = sys.argv[3:] or ["Overview"]
    out_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1560, "height": 1100})
        page.goto(f"http://localhost:{port}/", wait_until="domcontentloaded")
        page.wait_for_selector('[data-testid="stAppViewContainer"]', timeout=60_000)
        page.wait_for_timeout(5_000)

        for label in labels:
            if label != labels[0] or len(labels) > 1:
                try:
                    link = page.get_by_role("link", name=label, exact=True)
                    if link.count():
                        link.first.click()
                        page.wait_for_timeout(4_500)
                except Exception as exc:  # noqa: BLE001
                    print(f"  nav to {label!r} failed: {exc}")

            page.wait_for_timeout(1_200)
            slug = label.lower().replace(" ", "_")
            path = out_dir / f"{slug}.png"
            page.screenshot(path=str(path), full_page=True)
            print(f"  wrote {path}")

        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
