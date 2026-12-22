"""Render paper/plmgauge-paper.html to PDF.

One-time setup:
    pip install playwright && playwright install chromium

Usage:
    python paper/build_pdf.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "plmgauge-paper.html"
OUT = HERE / "plmgauge-paper.pdf"


def main() -> int:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright not installed. Run:")
        print("  pip install playwright && playwright install chromium")
        return 1

    if not SRC.exists():
        print(f"missing source: {SRC}")
        return 1

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(SRC.as_uri(), wait_until="networkidle")
        page.pdf(
            path=str(OUT),
            format="Letter",
            print_background=True,
            # APA 7 manuscript: 1-inch margins all round, running head flush
            # left and page number flush right in the top margin.
            margin={"top": "1in", "bottom": "1in",
                    "left": "1in", "right": "1in"},
            display_header_footer=True,
            header_template=(
                '<div style="width:100%;font-family:\'Times New Roman\',serif;'
                "font-size:12pt;color:#000;padding:0.5in 1in 0 1in;"
                'display:flex;justify-content:space-between;">'
                "<span>PLMGAUGE: A MEASUREMENT HARNESS</span>"
                '<span class="pageNumber"></span>'
                "</div>"
            ),
            footer_template="<div></div>",
        )
        browser.close()

    print(f"wrote {OUT}  ({OUT.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
