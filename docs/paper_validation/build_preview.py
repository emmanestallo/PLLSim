"""Build docs/paper_validation/index.html: the deck as one page you can open offline in any browser.

    python3 docs/paper_validation/build_preview.py

It reads deck.json (slide order), deck.css (the shared look) and slides/<id>.html, and lays each
1920x1080 slide out scaled to the window width, with its speaker notes underneath. The published,
editable deck is the claude.ai artifact named in README.md; this page is a read-only copy.
"""
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;700&family=JetBrains+Mono:wght@400;700&display=swap">
<style>
{css}
/* preview page: each slide on its 1920x1080 canvas, scaled to the window */
html, body {{ margin: 0; background: #E4EAF3; }}
.deck {{ display: flex; flex-direction: column; align-items: center; gap: 28px; padding: 24px 16px 64px; }}
.frame {{ width: calc(1920px * var(--s)); height: calc(1080px * var(--s)); overflow: hidden;
  box-shadow: 0 2px 10px rgba(15, 27, 45, 0.18); border-radius: 6px; background: #FBFCFE; }}
.frame > section {{ box-sizing: border-box; width: 1920px; height: 1080px; transform: scale(var(--s));
  transform-origin: top left; position: relative; overflow: hidden; }}
.frame p, .frame h1, .frame h2, .frame h3 {{ margin: 0; }}
.frame aside {{ display: none; }}
.in {{ animation: none; }}
x-connector {{ display: block; border-top: 3px solid #1F6FEB; }}
.meta {{ width: calc(1920px * var(--s)); font: 13px/1.5 'DM Sans', Arial, sans-serif; color: #3D4B61; }}
.meta b {{ color: #0F1B2D; }}
</style>
</head>
<body>
<div class="deck" id="deck">
{slides}
</div>
<script>
function fit() {{
  var s = Math.min(1, (window.innerWidth - 32) / 1920);
  document.documentElement.style.setProperty('--s', s);
}}
fit();
window.addEventListener('resize', fit);
</script>
</body>
</html>
"""


def copy_figures():
    """Copy the validation figures the slides reference (src="figures/...") into figures/."""
    import shutil
    src = HERE.parent.parent / "validation" / "figures"
    dst = HERE / "figures"
    dst.mkdir(exist_ok=True)
    used = set()
    for p in (HERE / "slides").glob("*.html"):
        used |= set(re.findall(r'src="figures/([^"]+)"', p.read_text()))
    for old in dst.glob("*.png"):
        if old.name not in used:
            old.unlink()
    for name in sorted(used):
        shutil.copy2(src / name, dst / name)


def main():
    copy_figures()
    deck = json.loads((HERE / "deck.json").read_text())
    css = (HERE / "deck.css").read_text()
    parts = []
    for n, sid in enumerate(deck["order"], 1):
        src = (HERE / "slides" / f"{sid}.html").read_text()
        notes = re.search(r"<aside>(.*?)</aside>", src, re.S)
        note = f" · {html.escape(notes.group(1).strip())}" if notes else ""
        parts.append(f'<div class="frame">{src}</div>\n<div class="meta"><b>{n} / {len(deck["order"])}</b>{note}</div>')
    out = HERE / "index.html"
    out.write_text(PAGE.format(title=html.escape(deck["title"]), css=css, slides="\n".join(parts)))
    print(f"{out}: {len(parts)} slides")


if __name__ == "__main__":
    main()
