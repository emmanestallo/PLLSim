"""Write the GUI's block glyphs (gui/icons.py) as SVG, for the block-configuration slides.

    python3 docs/block_config/make_icons.py

The glyph functions are replayed on a small recorder that turns QPainter calls into SVG elements, so the slides
show exactly what the GUI draws (QtSvg is not needed). Output: docs/block_config/icons/<type>.svg.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "gui"))

from pyqtgraph.Qt import QtGui  # noqa: E402

import icons  # noqa: E402

BLUE = "#1F6FEB"


class SvgPainter:
    """The subset of QPainter that gui/icons.py uses, recorded as SVG on the 50 x 20 glyph grid."""

    def __init__(self, color=BLUE):
        self.color = color
        self.out, self._pen, self._fill, self._stack = [], QtGui.QPen(), None, []

    def setRenderHint(self, *a):
        pass

    def save(self):
        self._stack.append((QtGui.QPen(self._pen), self._fill))

    def restore(self):
        self._pen, self._fill = self._stack.pop()

    def setPen(self, pen):
        self._pen = QtGui.QPen(pen)

    def pen(self):
        return QtGui.QPen(self._pen)

    def setBrush(self, b):
        if isinstance(b, QtGui.QColor):
            self._fill = b.name()
        elif isinstance(b, QtGui.QBrush) and b.style() != QtGui.QBrush().style():
            self._fill = b.color().name()
        else:
            self._fill = None                           # Qt.NoBrush

    def _style(self):
        w = self._pen.widthF()
        s = f'stroke="{self.color}" stroke-width="{w:.2f}" stroke-linecap="round" stroke-linejoin="round"'
        dash = self._pen.dashPattern()
        if self._pen.style() != QtGui.QPen().style() and dash:
            s += ' stroke-dasharray="' + " ".join(f"{x * w:.2f}" for x in dash) + '"'
        return s + (f' fill="{self.color}"' if self._fill else ' fill="none"')

    def drawPath(self, path):
        d, i, n = [], 0, path.elementCount()
        while i < n:
            e = path.elementAt(i)
            if e.isMoveTo():
                d.append(f"M{e.x:.2f} {e.y:.2f}")
                i += 1
            elif e.isLineTo():
                d.append(f"L{e.x:.2f} {e.y:.2f}")
                i += 1
            else:                                       # curveTo: this point and the next two
                c1, c2 = path.elementAt(i + 1), path.elementAt(i + 2)
                d.append(f"C{e.x:.2f} {e.y:.2f} {c1.x:.2f} {c1.y:.2f} {c2.x:.2f} {c2.y:.2f}")
                i += 3
        self.out.append(f'<path d="{" ".join(d)}" {self._style()}/>')

    def drawEllipse(self, c, rx, ry):
        self.out.append(f'<ellipse cx="{c.x():.2f}" cy="{c.y():.2f}" rx="{rx:.2f}" ry="{ry:.2f}" {self._style()}/>')

    def drawRect(self, r):
        self.out.append(f'<rect x="{r.x():.2f}" y="{r.y():.2f}" width="{r.width():.2f}" height="{r.height():.2f}" '
                        f'{self._style()}/>')


def svg(typ, color=BLUE, width=None, height=None, label=None):
    """Inline SVG of a block glyph (width/height in px; None leaves the viewBox to scale)."""
    p = SvgPainter(color)
    icons._pen(p, QtGui.QColor(color))
    icons.GLYPHS[typ](p)
    size = (f' width="{width}"' if width else "") + (f' height="{height}"' if height else "")
    pad = 2
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-pad} {-pad} {icons.GW + 2 * pad} {icons.GH + 2 * pad}"'
            f'{size} aria-label="{label or typ + " icon"}">' + "".join(p.out) + "</svg>")


def main():
    out = HERE / "icons"
    out.mkdir(exist_ok=True)
    for typ in icons.GLYPHS:
        (out / f"{typ}.svg").write_text(svg(typ, width=250, height=100) + "\n")
    print(f"{len(icons.GLYPHS)} icons in {out}")


if __name__ == "__main__":
    main()
