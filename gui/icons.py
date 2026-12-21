"""Block icons: a small vector glyph per block type, drawn in the body of each block on the canvas and next to
each type in the block library.

Every glyph is drawn on a 50 x 20 grid (y down) and scaled uniformly into the free space of the block, so it reads
at the 28 px body of a one-port block. The colour is the colour of the block's main output wire (theme.KIND).
A type without a glyph (a user's own block, a test fixture) gets none: draw_icon() never raises for it.
"""
import math

from pyqtgraph.Qt import QtCore, QtGui

from theme import C, KIND

Qt = QtCore.Qt
P = QtCore.QPointF
GW, GH = 50.0, 20.0            # glyph grid


def _pen(p, color, w=1.3, dash=False):
    pen = QtGui.QPen(color, w)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    if dash:
        pen.setDashPattern([2.5, 2.0])
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)


def _line(p, *pts):
    path = QtGui.QPainterPath(P(*pts[0]))
    for q in pts[1:]:
        path.lineTo(P(*q))
    p.drawPath(path)


def _arrow(p, x0, y0, x1, y1, head=3.0):
    _line(p, (x0, y0), (x1, y1))
    a = math.atan2(y1 - y0, x1 - x0)
    for s in (+1, -1):
        _line(p, (x1, y1), (x1 - head * math.cos(a + s * 0.5), y1 - head * math.sin(a + s * 0.5)))


def _sine(p, x0, x1, yc, amp, periods=1.0, n=40):
    _line(p, *[(x0 + (x1 - x0) * k / n, yc - amp * math.sin(2 * math.pi * periods * k / n)) for k in range(n + 1)])


def _osc(p, cx, cy, r):
    p.drawEllipse(P(cx, cy), r, r)
    _sine(p, cx - 0.72 * r, cx + 0.72 * r, cy, 0.42 * r)


def _lowpass(p, x0, x1, y0, y1, axes=True):
    """Magnitude of a low-pass: flat, then rolling off, on a pair of axes."""
    if axes:
        q = QtGui.QPen(p.pen())
        q.setWidthF(0.8)
        p.setPen(q)
        _line(p, (x0, y0 - 1), (x0, y1), (x1, y1))
        q.setWidthF(1.3)
        p.setPen(q)
    w = x1 - x0
    path = QtGui.QPainterPath(P(x0 + 1, y0 + 2))
    path.lineTo(P(x0 + 0.35 * w, y0 + 2))
    path.cubicTo(P(x0 + 0.55 * w, y0 + 2), P(x0 + 0.62 * w, y0 + 4), P(x1 - 1, y1 - 1.5))
    p.drawPath(path)


def _cap(p, x, ytop, ybot, w=7.0):
    """A capacitor to ground hanging from (x, ytop)."""
    mid = (ytop + ybot) / 2
    _line(p, (x, ytop), (x, mid - 1.4))
    _line(p, (x - w / 2, mid - 1.4), (x + w / 2, mid - 1.4))
    _line(p, (x - w / 2, mid + 1.4), (x + w / 2, mid + 1.4))
    _line(p, (x, mid + 1.4), (x, ybot))
    _line(p, (x - w / 3, ybot), (x + w / 3, ybot))


def _switch(p, x0, x1, y):
    """An open switch between x0 and x1 on a wire at height y."""
    _line(p, (x0, y), (x1 - 1.5, y - 4.5))
    p.drawEllipse(P(x1, y), 0.9, 0.9)


# ------------------------------------------------------------------------------------------- the glyphs
def g_vco(p):
    _osc(p, 25, 10, 9)


def g_dco(p):
    _osc(p, 31, 10, 9)
    _line(p, (5, 16), (9, 16), (9, 12), (13, 12), (13, 8), (17, 8), (17, 4))       # digital control word


def g_lf_vco(p):
    _lowpass(p, 2, 22, 3, 17)
    _osc(p, 37, 10, 8)


def g_reference(p):
    """Quartz crystal."""
    _line(p, (6, 10), (16, 10))
    _line(p, (16, 3), (16, 17))
    p.drawRect(QtCore.QRectF(19.5, 5, 11, 10))
    _line(p, (34, 3), (34, 17))
    _line(p, (34, 10), (44, 10))


def g_dtc(p):
    """An edge and its delayed copy, with the shift between them."""
    _line(p, (3, 16), (12, 16), (12, 4), (18, 4))
    c = QtGui.QPen(p.pen())
    _pen(p, c.color(), dash=True)
    _line(p, (22, 16), (34, 16), (34, 4), (46, 4))
    p.setPen(c)
    _arrow(p, 14, 10, 31.5, 10, head=2.6)


def g_spd(p):
    """Two capacitors and the switch between them."""
    _line(p, (4, 6), (17, 6))
    _switch(p, 17, 27, 6)
    _line(p, (27.9, 6), (46, 6))
    _cap(p, 11, 6, 18)
    _cap(p, 38, 6, 18)


def g_sspd(p):
    """A sine sampled at a few instants."""
    _sine(p, 3, 47, 10, 6.5, periods=2.0, n=80)
    for k in (0.15, 0.95, 1.75):
        x = 3 + 44 * k / 2.0
        y = 10 - 6.5 * math.sin(2 * math.pi * k)
        p.save()
        p.setBrush(p.pen().color())
        p.drawEllipse(P(x, y), 1.5, 1.5)
        p.restore()


def g_slope_spd(p):
    """An RC ramp on the sampling capacitor, switched onto the hold capacitor."""
    rc = [(9 + 7 * u / 8, 17 - 12 * (1 - math.exp(-2.5 * u / 8)) / (1 - math.exp(-2.5))) for u in range(9)]
    _line(p, (2, 17), *rc)                                      # flat, then the RC charging
    _line(p, (16, 6), (24, 6))
    _switch(p, 24, 32, 6)
    _line(p, (32.9, 6), (47, 6))
    _cap(p, 20, 6, 18, w=6)                                     # cs
    _cap(p, 40, 6, 18, w=6)                                     # ch


def g_bbpd(p):
    """The sign function."""
    q = QtGui.QPen(p.pen())
    q.setWidthF(0.7)
    p.setPen(q)
    _line(p, (4, 10), (46, 10))
    _line(p, (25, 2), (25, 18))
    q.setWidthF(1.5)
    p.setPen(q)
    _line(p, (6, 15.5), (25, 15.5), (25, 4.5), (44, 4.5))


def g_gm(p):
    """Transconductor: an amplifier whose output is a current."""
    _line(p, (5, 7), (12, 7))
    _line(p, (5, 13), (12, 13))
    path = QtGui.QPainterPath(P(12, 2.5))
    path.lineTo(P(12, 17.5))
    path.lineTo(P(27, 10))
    path.closeSubpath()
    p.drawPath(path)
    _arrow(p, 27, 10, 45, 10, head=3.0)


def g_loop_filter(p):
    _lowpass(p, 7, 43, 3, 17)


def g_divider(p):
    """A fast clock above, the divided clock below."""
    pts, x, hi = [], 4.0, False
    while x < 46:
        y = 2.5 if hi else 7.5
        pts += [(x, y), (min(x + 3, 46), y)]
        x += 3
        hi = not hi
    _line(p, *pts)
    pts, x, hi = [], 4.0, False
    while x < 46:
        y = 12.5 if hi else 17.5
        pts += [(x, y), (min(x + 12, 46), y)]
        x += 12
        hi = not hi
    _line(p, *pts)


def g_dsm(p):
    """A multi-level code dithering around its mean."""
    levels = [10, 4, 16, 10, 10, 4, 16, 10, 4, 10, 16, 10, 4, 16]
    pts = []
    for k, y in enumerate(levels):
        x = 4 + 3 * k
        pts += [(x, y), (x + 3, y)]
    _line(p, *pts)


def g_lms(p):
    """An adaptive coefficient settling onto its target."""
    c = QtGui.QPen(p.pen())
    _pen(p, c.color(), w=0.9, dash=True)
    _line(p, (4, 5), (46, 5))
    p.setPen(c)
    pts = []
    for k in range(29):
        x = 4 + 1.5 * k
        pts.append((x, 5 + 12 * math.exp(-(x - 4) / 9) + (0.9 if k % 2 else -0.9) * (0.3 + 0.7 * math.exp(-(x - 4) / 20))))
    _line(p, *pts)


def g_dlf(p):
    """Proportional-integral step response, sample by sample."""
    q = QtGui.QPen(p.pen())
    q.setWidthF(0.8)
    p.setPen(q)
    _line(p, (4, 18), (47, 18))
    q.setWidthF(1.2)
    p.setPen(q)
    for k in range(10):
        x = 7 + 4.3 * k
        y = 18 - (5 + 1.2 * k)
        _line(p, (x, 18), (x, y))
        p.save()
        p.setBrush(q.color())
        p.drawEllipse(P(x, y), 1.1, 1.1)
        p.restore()


def g_cmp(p):
    """Comparator: an amplifier whose output is a decision, low or high."""
    _line(p, (4, 7), (10, 7))
    _line(p, (4, 13), (10, 13))
    path = QtGui.QPainterPath(P(10, 2.5))
    path.lineTo(P(10, 17.5))
    path.lineTo(P(25, 10))
    path.closeSubpath()
    p.drawPath(path)
    _line(p, (25, 10), (30, 10))
    _line(p, (30, 15), (38, 15), (38, 5), (46, 5))


def g_vdac(p):
    """A DAC (the pentagon) with the staircase of its codes."""
    path = QtGui.QPainterPath(P(5, 2.5))
    path.lineTo(P(30, 2.5))
    path.lineTo(P(39, 10))
    path.lineTo(P(30, 17.5))
    path.lineTo(P(5, 17.5))
    path.closeSubpath()
    p.drawPath(path)
    _line(p, (9, 14.5), (14, 14.5), (14, 11.5), (19, 11.5), (19, 8.5), (24, 8.5), (24, 5.5), (29, 5.5))
    _line(p, (39, 10), (46, 10))


def g_pswap(p):
    """A differential pair, crossed."""
    _line(p, (4, 5), (17, 5), (33, 15), (46, 15))
    _line(p, (4, 15), (17, 15), (33, 5), (46, 5))


def g_fold_spd(p):
    """The folded on-time |u| (a V about u = 0), switched onto the hold capacitor."""
    c = QtGui.QPen(p.pen())
    _pen(p, c.color(), w=0.8, dash=True)
    _line(p, (9, 3), (9, 18))                                   # u = 0
    p.setPen(c)
    _line(p, (2, 6), (9, 17), (16, 6), (24, 6))
    _switch(p, 24, 32, 6)
    _line(p, (32.9, 6), (47, 6))
    _cap(p, 40, 6, 18, w=6)


def g_fold_lms(p):
    """The signed quantization error (a sawtooth) with its negative half folded up: the magnitude |u|."""
    c = QtGui.QPen(p.pen())
    _pen(p, c.color(), w=0.9, dash=True)
    for x in (4, 25):
        _line(p, (x, 17), (x + 10.5, 10))                       # the half of u below zero
    p.setPen(c)
    _line(p, (4, 3), (14.5, 10), (25, 3), (35.5, 10), (46, 3))  # |u|


GLYPHS = {"vco": g_vco, "dco": g_dco, "lf_vco": g_lf_vco, "reference": g_reference, "dtc": g_dtc, "spd": g_spd,
          "sspd": g_sspd, "slope_spd": g_slope_spd, "bbpd": g_bbpd, "gm": g_gm, "loop_filter": g_loop_filter,
          "divider": g_divider, "dsm": g_dsm, "lms": g_lms, "dlf": g_dlf, "cmp": g_cmp, "vdac": g_vdac,
          "pswap": g_pswap, "fold_spd": g_fold_spd, "fold_lms": g_fold_lms}


def icon_color(cls):
    """The colour of the block's main (first) output wire, or the pin colour."""
    outs = getattr(cls, "outputs", None) or []
    return QtGui.QColor(KIND.get(outs[0].kind, C["pin"]) if outs else C["pin"])


def draw_icon(p, typ, rect, color, max_scale=1.6):
    """Draw the glyph of block type typ centred in rect (item coordinates). Returns False when there is none or it
    does not fit."""
    g = GLYPHS.get(typ)
    if g is None or rect.width() < 24 or rect.height() < 10:
        return False
    s = min(rect.width() / GW, rect.height() / GH, max_scale)
    p.save()
    try:
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.translate(rect.center().x() - GW * s / 2, rect.center().y() - GH * s / 2)
        p.scale(s, s)
        _pen(p, color)
        g(p)
    except Exception:              # a broken glyph must never break the canvas
        return False
    finally:
        p.restore()
    return True


def library_icon(typ, cls, w=50, h=20, dpr=2.0):
    """QIcon of a block type for the library list (empty icon when the type has no glyph)."""
    pm = QtGui.QPixmap(int(w * dpr), int(h * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    if typ in GLYPHS:
        p = QtGui.QPainter(pm)
        draw_icon(p, typ, QtCore.QRectF(0, 0, w, h), icon_color(cls), max_scale=1.0)
        p.end()
    return QtGui.QIcon(pm)
