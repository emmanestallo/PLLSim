"""Export a slide deck folder (deck.json, deck.css, slides/<id>.html) to a PDF, one 1920x1080 slide per page,
without speaker notes, using headless Chrome.

    python3 docs/export_pdf.py docs/paper_validation docs/slides

Writes <deck>/<deck>.pdf (e.g. docs/paper_validation/paper_validation.pdf). The print page is written to
<deck>/print.html next to the figures, used, and removed.
"""
import html
import json
import shutil
import subprocess
import sys
from pathlib import Path

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;700&family=JetBrains+Mono:wght@400;700&display=swap">
<style>
{css}
@page {{ size: 1920px 1080px; margin: 0; }}
html, body {{ margin: 0; padding: 0; background: #FBFCFE; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
body > section {{ box-sizing: border-box; width: 1920px; height: 1080px; overflow: hidden; position: relative;
  break-after: page; page-break-after: always; }}
body > section:last-of-type {{ break-after: auto; page-break-after: auto; }}
section p, section h1, section h2, section h3 {{ margin: 0; }}
aside {{ display: none; }}
.in {{ animation: none !important; opacity: 1 !important; transform: none !important; }}
x-connector {{ display: block; border-top: 3px solid #1F6FEB; }}
</style>
</head>
<body>
{slides}
</body>
</html>
"""


def chrome():
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        p = shutil.which(name)
        if p:
            return p
    raise SystemExit("no Chrome/Chromium found")


def export(deck_dir):
    d = Path(deck_dir).resolve()
    deck = json.loads((d / "deck.json").read_text())
    css = (d / "deck.css").read_text()
    slides = "\n".join((d / "slides" / f"{sid}.html").read_text() for sid in deck["order"])
    page = d / "print.html"
    page.write_text(PAGE.format(title=html.escape(deck["title"]), css=css, slides=slides))
    out = d / f"{d.name}.pdf"
    try:
        subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--virtual-time-budget=15000", "--run-all-compositor-stages-before-draw",
                        f"--print-to-pdf={out}", page.as_uri()],
                       check=True, capture_output=True, timeout=180)
    finally:
        page.unlink(missing_ok=True)
    print(f"{out}: {len(deck['order'])} slides, {out.stat().st_size / 1024:.0f} kB")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        export(arg)
