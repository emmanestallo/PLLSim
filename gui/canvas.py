"""Block diagram canvas: blocks, ports, orthogonal wires.

Drag from a pin to another pin to wire them. Click a wire (or an output pin) to plot it,
Ctrl+click to add it to the plot. Drag a wire to move that segment; Reset Wire Route (Edit menu or
right-click) routes it automatically again. Ctrl+drag from a wire to an input pin, or drag from an input
pin onto a wire, branches the wire there: a junction dot marks the branch point, and dragging the dot
slides it along the wire. Ctrl+R / Ctrl+Shift+R rotate the selected blocks by 90°,
Ctrl+M / Ctrl+Shift+M mirror them left-right / top-bottom; their text stays upright. Double-click a
block, or click its { } button, to edit its code. Delete removes the selection. Wheel zooms, dragging
the background pans.

A block's orientation is saved as "rot" (0, 90, 180, 270 degrees clockwise) and "flip" (mirrored
left-right after the rotation); a wire moved by hand saves "route", the position of each segment
between the two end segments (y of a horizontal one, x of a vertical one). A branch saves "tap": "on", the
input that the wire it branches from drives (the same output drives both), and "at", the junction point.
"""
from types import SimpleNamespace

from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from pllsim import PLOTTABLE, TIME
from icons import draw_icon, icon_color
from theme import C, KIND

Qt = QtCore.Qt
P = QtCore.QPointF
QAction = getattr(QtGui, "QAction", None) or QtWidgets.QAction
GRID = 10


def snap(v):
    return round(v / GRID) * GRID


def orient(rot, flip):
    """(vertical, inputs on the left of the drawing, rows reversed) for a block turned rot degrees
    clockwise, then mirrored left-right if flip. The block is drawn upright: as is at 0 and 180, turned a
    quarter counter-clockwise at 90 and 270 (its text reads bottom to top), never mirrored or upside down;
    the rotation and mirror move the pins."""
    left, rev = {0: (True, False), 90: (False, True), 180: (False, True), 270: (True, False)}[rot]
    vertical = rot in (90, 270)
    if flip:
        if vertical:
            rev = not rev
        else:
            left = not left
    return vertical, left, rev


# ---------------------------------------------------------------- orthogonal routes
# Points are (x, y) tuples, directions (dx, dy) unit vectors, rects (x0, y0, x1, y1).
def tidy(pts):
    """Drop repeated points and merge straight runs, so consecutive segments turn."""
    out = []
    for q in pts:
        if out and q == out[-1]:
            continue
        if len(out) >= 2 and (out[-2][0] == out[-1][0] == q[0] or out[-2][1] == out[-1][1] == q[1]):
            out[-1] = q
            if out[-1] == out[-2]:
                out.pop()
            continue
        out.append(q)
    return out


def along(p, horizontal):
    """The coordinate of a horizontal (y) or vertical (x) segment through p."""
    return p[1] if horizontal else p[0]


def full_coords(route, a, da, b, db):
    """Coordinates of every segment of a hand-moved wire, or None if its turns no longer fit the pins."""
    ha, hb = da[1] == 0, db[1] == 0
    full = [along(a, ha), *route, along(b, hb)]
    return full if (((len(full) - 1) % 2 == 0) == ha) == hb else None


def points_of(full, a, b, ha):
    """Corner points of the wire whose segments sit at `full`; the first one is horizontal if ha."""
    pts = [a]
    for j in range(len(full) - 1):
        pts.append((full[j + 1], full[j]) if (j % 2 == 0) == ha else (full[j], full[j + 1]))
    return pts + [b]


def coords_of(pts, ha, hb):
    """Inverse of points_of: segment coordinates of an orthogonal path, padded with an empty segment at
    an end that does not leave its pin along the pin's axis."""
    pts = tidy(pts)
    segs = [p[1] == q[1] for p, q in zip(pts, pts[1:])]       # True: horizontal
    full = [along(p, h) for p, h in zip(pts, segs)]
    if not segs or segs[0] != ha:
        full.insert(0, along(pts[0], ha))
    if not segs or segs[-1] != hb:
        full.append(along(pts[-1], hb))
    return full


def crosses(p, q, r):
    """Does the axis-aligned segment p-q pass through the inside of rect r?"""
    return (min(p[0], q[0]) < r[2] - 1 and max(p[0], q[0]) > r[0] + 1
            and min(p[1], q[1]) < r[3] - 1 and max(p[1], q[1]) > r[1] + 1)


def cost(pts, rects):
    """Length, plus a little per bend and a lot per pass through a block or turn back on itself."""
    total, bad, dirs = 0, 0, []
    for p, q in zip(pts, pts[1:]):
        dx, dy = q[0] - p[0], q[1] - p[1]
        total += abs(dx) + abs(dy)
        bad += sum(crosses(p, q, r) for r in rects)
        if dx or dy:
            dirs.append(((dx > 0) - (dx < 0), (dy > 0) - (dy < 0)))
    for d0, d1 in zip(dirs, dirs[1:]):
        total += 20 * (d0 != d1)
        bad += d0 == (-d1[0], -d1[1])
    return total + 1000 * bad


def auto_route(a, da, b, db, boxes, bodies, idx, lane, others=()):
    """Corner points of a wire from pin a (pointing da) to pin b (pointing db). boxes and bodies are the two
    blocks' bounding and body rects, others the body rects of every block, idx the input's index on its
    block, lane() the wire's feedback lane. The route is found in a frame where a points along +x: two pins
    that face each other keep the original two rules (turn just before b, or go around below both blocks);
    any other pair takes the shortest of a few L, Z and U shapes around its two blocks, avoiding blocks."""
    def fwd(x, y):
        return x * da[0] + y * da[1], y * da[0] - x * da[1]

    def back(u, v):
        return u * da[0] - v * da[1], u * da[1] + v * da[0]

    def frame(r):
        (x0, y0), (x1, y1) = fwd(r[0], r[1]), fwd(r[2], r[3])
        return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)

    (ax, ay), (bx, by), e = fwd(*a), fwd(*b), fwd(*db)
    if e == (-1, 0) and bx >= ax + 30:          # forward: turn just before the destination
        mx = max(ax + 12, bx - 16 - 8 * idx)
        mid = [(mx, ay), (mx, by)]
    elif e == (-1, 0):                          # feedback: go around below both blocks
        n = lane()
        y = max(frame(r)[3] for r in boxes) + 16 + 10 * n
        x1, x2 = ax + 14 + 6 * n, bx - 14 - 6 * n
        mid = [(x1, ay), (x1, y), (x2, y), (x2, by)]
    else:
        n = lane()
        rects, avoid = [frame(r) for r in bodies], [frame(r) for r in others or bodies]
        s, m = 16 + 6 * n, 16 + 10 * n
        a1, b1 = (ax + s, ay), (bx + e[0] * s, by + e[1] * s)
        xs = [(a1[0] + b1[0]) / 2, max(r[2] for r in rects) + m, min(r[0] for r in rects) - m]
        ys = [(a1[1] + b1[1]) / 2, max(r[3] for r in rects) + m, min(r[1] for r in rects) - m]
        span = (min(xs[2], a1[0], b1[0]), min(ys[2], a1[1], b1[1]), max(xs[1], a1[0], b1[0]),
                max(ys[1], a1[1], b1[1]))
        for r in avoid:                          # also go around a block that stands in between
            if r[0] < span[2] and r[2] > span[0] and r[1] < span[3] and r[3] > span[1]:
                xs += [r[0] - m, r[2] + m]
                ys += [r[1] - m, r[3] + m]
        cands = [[(b1[0], a1[1])], [(a1[0], b1[1])]]
        cands += [[(x, a1[1]), (x, b1[1])] for x in xs] + [[(a1[0], y), (b1[0], y)] for y in ys]
        best = min(cands, key=lambda c: cost([(ax, ay), a1, *c, b1, (bx, by)], avoid))
        mid = [a1, *best, b1]
    return [a] + [back(*q) for q in mid] + [b]


def moved(full, j, v, a, da, b, db):
    """Segment coordinates after segment j is dragged to v. An end segment is held by its pin, so dragging
    it puts a jog next to the pin and moves the part beyond it."""
    ha, hb = da[1] == 0, db[1] == 0

    def jog(p, d, h, toward):
        x0, sign = along(p, not h), d[0] if h else d[1]
        gap = (toward - x0) * sign
        return x0 + sign * (gap / 2 if 0 < gap < 4 * GRID else 2 * GRID)

    n = len(full)
    head, tail = full[:j], full[j + 1:]
    if j == 0:
        head = [full[0], jog(a, da, ha, full[1] if n > 1 else along(b, not hb))]
    if j == n - 1:
        tail = [jog(b, db, hb, full[-2] if n > 1 else along(a, not ha)), full[-1]]
    return head + [v] + tail


def simplified(full):
    """Remove the empty segments a drag leaves (the two on either side are then in line)."""
    full, j = list(full), 1
    while j <= len(full) - 2:
        if full[j - 1] == full[j + 1]:
            del full[j:j + 2]
            j = max(1, j - 1)
        else:
            j += 1
    return full


def nearest_on(pts, q):
    """(the point of the polyline pts nearest q, whether that segment is horizontal)."""
    best = None
    for p, r in zip(pts, pts[1:]):
        if p == r:
            continue
        x = min(max(q[0], min(p[0], r[0])), max(p[0], r[0]))
        y = min(max(q[1], min(p[1], r[1])), max(p[1], r[1]))
        d = abs(q[0] - x) + abs(q[1] - y)
        if best is None or d < best[0]:
            best = (d, (x, y), p[1] == r[1])
    return (best[1], best[2]) if best else (pts[0], True)


def clean(v):
    return int(v) if float(v).is_integer() else round(v, 2)


# ---------------------------------------------------------------- items
class BlockItem(QtWidgets.QGraphicsObject):
    W, HEAD, ROW = 170, 28, 20

    def __init__(self, spec, cls, canvas):
        super().__init__()
        self.spec, self.cls, self.canvas = spec, cls, canvas
        self.setFlags(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsMovable
                      | QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
                      | QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self._old = P(0, 0)
        self.setPos(spec.get("x", 0), spec.get("y", 0))
        self.setZValue(1)
        self.setAcceptHoverEvents(True)
        self.hover_pin = None
        self.error = False

    # orientation
    def orientation(self):
        return round(self.spec.get("rot", 0) / 90) % 4 * 90, bool(self.spec.get("flip", False))

    def layout(self):
        return orient(*self.orientation())

    def set_orientation(self, rot, flip):
        """Turn the block about its centre; saved only when not the default."""
        c = self.mapToScene(self.body().center())
        self.prepareGeometryChange()
        for k, v, default in (("rot", rot % 360, 0), ("flip", flip, False)):
            if v == default:
                self.spec.pop(k, None)
            else:
                self.spec[k] = v
        self.setPos(c - self.body().center())
        self.update()

    def rotate(self, deg):
        """Turn by deg (+90 clockwise, -90 counter-clockwise) as seen on the canvas."""
        rot, flip = self.orientation()
        self.set_orientation(rot - deg if flip else rot + deg, flip)

    def mirror(self, vertical=False):
        """Mirror left-right, or top-bottom (a left-right mirror and a half turn)."""
        rot, flip = self.orientation()
        self.set_orientation(rot + 180 if vertical else rot, not flip)

    # geometry: the block is drawn in an upright frame W wide, height() tall, then turned by frame()
    def rows(self):
        return max(len(self.cls.inputs), len(self.cls.outputs), 1)

    def height(self):
        return self.HEAD + self.ROW * self.rows() + 8

    def frame(self):
        """Drawing frame -> item coordinates: a quarter turn counter-clockwise for a vertical block."""
        return QtGui.QTransform(0, -1, 1, 0, 0, self.W) if self.layout()[0] else QtGui.QTransform()

    def to_frame(self, local):
        return self.frame().inverted()[0].map(local)

    def body(self):
        return self.frame().mapRect(QtCore.QRectF(0, 0, self.W, self.height()))

    def boundingRect(self):
        return self.frame().mapRect(QtCore.QRectF(-6, -2, self.W + 12, self.height() + 4))

    def code_rect(self):
        return QtCore.QRectF(self.W - 30, 4, 24, self.HEAD - 8)

    def ports(self, side):
        return self.cls.inputs if side == "in" else self.cls.outputs

    def pin_frame(self, side, i):
        """(pin centre in the frame, whether it is on the frame's left edge)."""
        _, left, rev = self.layout()
        on_left = (side == "in") == left
        row = self.rows() - 1 - i if rev else i
        return P(0 if on_left else self.W, self.HEAD + self.ROW * (row + 0.5) + 4), on_left

    def pin_local(self, side, i):
        return self.frame().map(self.pin_frame(side, i)[0])

    def pin_dir(self, side, i):
        """The way the pin points, out of the block, as (dx, dy)."""
        d = -1 if self.pin_frame(side, i)[1] else 1
        return (0, -d) if self.layout()[0] else (d, 0)

    def pin(self, side, name):
        """(scene position, direction) of a pin, or None."""
        i = next((j for j, p in enumerate(self.ports(side)) if p.name == name), None)
        return None if i is None else (self.mapToScene(self.pin_local(side, i)), self.pin_dir(side, i))

    def pin_pos(self, side, name):
        hit = self.pin(side, name)
        return hit and hit[0]

    def port_at(self, scene_pt, tol=8):
        """(side, port) of the pin under a scene point, or None."""
        fp = self.to_frame(self.mapFromScene(scene_pt))
        for side in ("in", "out"):
            for i, p in enumerate(self.ports(side)):
                d = fp - self.pin_frame(side, i)[0]
                if abs(d.x()) <= tol and abs(d.y()) <= self.ROW / 2:
                    return side, p
        return None

    # drawing
    def paint(self, p, opt, widget=None):
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.setTransform(self.frame(), True)
        r = QtCore.QRectF(0, 0, self.W, self.height())
        sel = self.isSelected()
        border = QtGui.QColor(C["error"] if self.error else C["accent"] if sel else C["block_border"])
        p.setPen(QtGui.QPen(border, 1.5 if sel or self.error else 1))
        p.setBrush(QtGui.QColor(C["block_bg"]))
        p.drawRoundedRect(r, 4, 4)
        head = QtCore.QRectF(0.5, 0.5, self.W - 1, self.HEAD)
        path = QtGui.QPainterPath()
        path.addRoundedRect(head, 4, 4)
        path.addRect(QtCore.QRectF(0.5, self.HEAD / 2, self.W - 1, self.HEAD / 2))
        p.fillPath(path.simplified(), QtGui.QColor(C["block_head"]))
        p.setPen(QtGui.QPen(QtGui.QColor(C["border"]), 1))
        p.drawLine(P(0.5, self.HEAD), P(self.W - 0.5, self.HEAD))

        f = QtGui.QFont(p.font())
        f.setPixelSize(12)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QtGui.QColor(C["fg_hi"]))
        p.drawText(QtCore.QRectF(8, 0, self.W - 40, self.HEAD),
                   int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self.spec["id"])
        f.setBold(False)
        f.setPixelSize(10)
        p.setFont(f)
        p.setPen(QtGui.QColor(C["dim"]))
        # block type, right-aligned before the code button
        p.drawText(QtCore.QRectF(8, 0, self.W - 38, self.HEAD),
                   int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight), self.spec["type"])
        # code button
        cr = self.code_rect()
        if self.hover_pin == "code":
            p.fillRect(cr, QtGui.QColor(C["veil"]))
        p.setPen(QtGui.QColor(C["accent"] if self.hover_pin == "code" else C["muted"]))
        f.setPixelSize(11)
        f.setBold(True)
        p.setFont(f)
        p.drawText(cr, int(Qt.AlignmentFlag.AlignCenter), "{ }")

        f.setBold(False)
        f.setPixelSize(11)
        p.setFont(f)
        pins = [(side, i, port, *self.pin_frame(side, i))
                for side in ("in", "out") for i, port in enumerate(self.ports(side))]
        # the block's icon, centred in the body between the labels on its left and right
        fm = QtGui.QFontMetricsF(f)
        lw = max((fm.horizontalAdvance(self.label(s, q, L)) for s, _, q, _, L in pins if L), default=-10.0)
        rw = max((fm.horizontalAdvance(self.label(s, q, L)) for s, _, q, _, L in pins if not L), default=-10.0)
        draw_icon(p, self.spec["type"], QtCore.QRectF(16 + lw, self.HEAD + 2, self.W - 32 - lw - rw,
                                                      self.height() - self.HEAD - 5), icon_color(self.cls))
        for side, i, port, c, on_left in pins:
            col = QtGui.QColor(KIND.get(port.kind, C["pin"]))
            hot = self.hover_pin == (side, port.name)
            p.setPen(QtGui.QPen(col, 1.5))
            p.setBrush(col if hot or self.canvas.is_connected(self.spec["id"], side, port.name)
                       else QtGui.QColor(C["block_bg"]))
            p.drawEllipse(c, 4.5 if hot else 3.5, 4.5 if hot else 3.5)
            p.setPen(QtGui.QColor(C["fg"]))
            if on_left:
                p.drawText(QtCore.QRectF(10, c.y() - 9, self.W / 2, 18),
                           int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                           self.label(side, port, True))
            else:
                p.drawText(QtCore.QRectF(self.W / 2 - 10, c.y() - 9, self.W / 2, 18),
                           int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight),
                           self.label(side, port, False))

    @staticmethod
    def label(side, port, on_left):
        """Port name, with z⁻¹ on the inner side for a delayed input or a registered output."""
        if not getattr(port, "delay" if side == "in" else "registered", False):
            return port.name
        return port.name + " z⁻¹" if on_left else "z⁻¹ " + port.name

    # interaction
    def hoverMoveEvent(self, e):
        hp = self.port_at(e.scenePos())
        hp = (hp[0], hp[1].name) if hp else ("code" if self.code_rect().contains(self.to_frame(e.pos())) else None)
        if hp != self.hover_pin:
            self.hover_pin = hp
            self.update()
        port = self.port_at(e.scenePos())
        if port:
            o = port[1]
            hint = f"{o.name}: {o.kind}"
            if port[0] == "out" and o.kind in PLOTTABLE:
                hint += " — click to plot"
            elif port[0] == "out" and o.kind == TIME:
                hint += " — click for its phase noise"
            self.setToolTip(hint)
        elif hp == "code":
            self.setToolTip("Edit the code of this block type")
        else:
            self.setToolTip(self.cls.doc)

    def hoverLeaveEvent(self, e):
        self.hover_pin = None
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.code_rect().contains(self.to_frame(e.pos())):
            self.canvas.openCode.emit(self.spec["type"])
            e.accept()
            return
        super().mousePressEvent(e)

    def mouseDoubleClickEvent(self, e):
        self.canvas.openCode.emit(self.spec["type"])

    def itemChange(self, change, value):
        if change == QtWidgets.QGraphicsItem.GraphicsItemChange.ItemPositionChange:
            self._old = self.pos()
            return P(snap(value.x()), snap(value.y()))
        if change == QtWidgets.QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self.spec["x"], self.spec["y"] = self.pos().x(), self.pos().y()
            self.canvas.block_moved(self, self.pos() - self._old)
            self.canvas.route_all()
            self.canvas.changed.emit()
        if change == QtWidgets.QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self.canvas.selection_changed()
        return super().itemChange(change, value)


class WireItem(QtWidgets.QGraphicsPathItem):
    def __init__(self, wire, kind, canvas):
        super().__init__()
        self.wire, self.kind, self.canvas = wire, kind, canvas
        self.setFlags(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setAcceptHoverEvents(True)
        self.setZValue(0)
        self.hot = False
        self.probed = False
        self.pts = []             # corner points, pin to pin, as routed
        self.grab = None          # segment held by the mouse: SimpleNamespace(j, full, h, press, moved)
        self.junction = None      # (point, direction) where a branch leaves the wire it taps, or None
        self.restyle()

    def key(self):
        return ".".join(self.wire["src"])

    def restyle(self):
        col = QtGui.QColor(KIND.get(self.kind, C["pin"]))
        if not (self.hot or self.isSelected() or self.probed):
            col.setAlpha(190)
        w = 3 if self.hot or self.isSelected() else 2.2 if self.probed else 1.6
        pen = QtGui.QPen(col, w)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        self.setPen(pen)

    def set_points(self, pts):
        self.pts = pts
        path = QtGui.QPainterPath(P(*pts[0]))
        for q in pts[1:]:
            path.lineTo(P(*q))
        self.setPath(path)

    def boundingRect(self):
        r = super().boundingRect()
        return r.adjusted(-5, -5, 5, 5) if self.junction else r

    def paint(self, p, opt, widget=None):
        super().paint(p, opt, widget)
        if self.junction:
            col = QtGui.QColor(self.pen().color())
            col.setAlpha(255)
            p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            r = 4.5 if self.hot or self.isSelected() else 3.5
            p.drawEllipse(P(*self.pts[0]), r, r)

    def shape(self):
        s = QtGui.QPainterPathStroker()
        s.setWidth(10)
        return s.createStroke(self.path())

    def segment_at(self, sp, pts=None):
        """Index of the segment of pts (default: as drawn) nearest the scene point sp."""
        pts = pts or self.pts
        best, j_best = None, None
        for j, (p, q) in enumerate(zip(pts, pts[1:])):
            if p == q:
                continue
            x = min(max(sp.x(), min(p[0], q[0])), max(p[0], q[0]))
            y = min(max(sp.y(), min(p[1], q[1])), max(p[1], q[1]))
            d = abs(sp.x() - x) + abs(sp.y() - y)
            if best is None or d < best:
                best, j_best = d, j
        return j_best

    def hoverEnterEvent(self, e):
        self.hot = True
        self.restyle()
        plot = ("click to plot, Ctrl+click to add" if self.kind in PLOTTABLE
                else "click for its phase noise" if self.kind == TIME else "not plottable")
        self.setToolTip(f"{'.'.join(self.wire['src'])} → {'.'.join(self.wire['dst'])}  ({self.kind}; {plot}; "
                        "drag to move this segment, Ctrl+drag to an input to branch it)")

    def hoverMoveEvent(self, e):
        j = self.segment_at(e.scenePos())
        if j is not None:
            p, q = self.pts[j], self.pts[j + 1]
            near_dot = self.junction and abs(e.scenePos().x() - p[0]) + abs(e.scenePos().y() - p[1]) < 7 and j == 0
            self.setCursor(Qt.CursorShape.SizeAllCursor if near_dot
                           else Qt.CursorShape.SizeVerCursor if p[1] == q[1] else Qt.CursorShape.SizeHorCursor)

    def hoverLeaveEvent(self, e):
        self.hot = False
        self.unsetCursor()
        self.restyle()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            sp, q = e.scenePos(), self.pts[0] if self.pts else None
            if self.junction and abs(sp.x() - q[0]) + abs(sp.y() - q[1]) < 7:
                self.grab = SimpleNamespace(dot=True)
            else:
                self.grab = self.canvas.grab_segment(self, sp)
            if self.grab:
                self.grab.press, self.grab.moved = e.screenPos(), False
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        g = self.grab
        if g is None or (not g.moved and (e.screenPos() - g.press).manhattanLength() < 4):
            return
        g.moved = True
        if getattr(g, "dot", False):
            self.canvas.slide_junction(self, e.scenePos())
        else:
            self.canvas.drag_segment(self, g, e.scenePos())

    def mouseReleaseEvent(self, e):
        g, self.grab = self.grab, None
        if e.button() == Qt.MouseButton.LeftButton:
            if g is not None and g.moved:
                self.canvas.drop_segment(self)
            else:
                add = bool(e.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
                self.canvas.probe.emit(self.key(), add)
        super().mouseReleaseEvent(e)

    def itemChange(self, change, value):
        if change == QtWidgets.QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self.restyle()
            self.canvas.selection_changed()
        return super().itemChange(change, value)


class Canvas(QtWidgets.QGraphicsView):
    openCode = QtCore.Signal(str)
    probe = QtCore.Signal(str, bool)
    changed = QtCore.Signal()
    selected = QtCore.Signal(object)
    dropped = QtCore.Signal(str, QtCore.QPointF)

    def __init__(self):
        super().__init__()
        self.scene_ = QtWidgets.QGraphicsScene(self)
        self.scene_.setSceneRect(-4000, -4000, 8000, 8000)
        self.setScene(self.scene_)
        self.setRenderHints(QtGui.QPainter.RenderHint.Antialiasing | QtGui.QPainter.RenderHint.TextAntialiasing)
        self.setViewportUpdateMode(QtWidgets.QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QtWidgets.QGraphicsView.DragMode.ScrollHandDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.setAcceptDrops(True)
        self.setBackgroundBrush(QtGui.QColor(C["editor"]))
        self.diagram, self.lib = None, {}
        self.blocks, self.wires = {}, []
        self.drag = None          # new wire being drawn: SimpleNamespace(start, temp, pin or tap)
        self.probed = set()
        # Edit menu and right-click menu; the keys work while the canvas has the focus
        self.act_rot_cw = self._action("Rotate 90° Clockwise", "Ctrl+R", lambda: self.rotate_selected(90))
        self.act_rot_ccw = self._action("Rotate 90° Counter-Clockwise", "Ctrl+Shift+R",
                                        lambda: self.rotate_selected(-90))
        self.act_mirror = self._action("Mirror Left–Right", "Ctrl+M", lambda: self.mirror_selected(False))
        self.act_mirror_v = self._action("Mirror Top–Bottom", "Ctrl+Shift+M", lambda: self.mirror_selected(True))
        self.act_reset = self._action("Reset Wire Route", None, self.reset_routes)
        self.act_delete = self._action("Delete", "Del", self.delete_selected)
        self.edit_actions = [self.act_rot_cw, self.act_rot_ccw, self.act_mirror, self.act_mirror_v, None,
                             self.act_reset, None, self.act_delete]

    def retheme(self):
        """Repaint in the current theme's colors."""
        self.setBackgroundBrush(QtGui.QColor(C["editor"]))
        for w in self.wires:
            w.restyle()
        self.viewport().update()

    def _action(self, text, keys, slot):
        a = QAction(text, self)
        if keys:
            a.setShortcut(QtGui.QKeySequence(keys))
            a.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        a.triggered.connect(lambda *_: slot())
        self.addAction(a)
        return a

    # ------------------------------------------------ model
    def load(self, diagram, lib):
        self.diagram, self.lib = diagram, lib
        self.scene_.clear()
        self.blocks, self.wires = {}, []
        for b in diagram["blocks"]:
            self.add_block_item(b)
        self.rebuild_wires()

    def add_block_item(self, spec):
        cls = self.lib.get(spec["type"])
        if cls is None:                      # type missing: draw an empty block
            cls = SimpleNamespace(name=spec["type"], inputs=[], outputs=[], params={}, doc="missing block file")
        it = BlockItem(spec, cls, self)
        self.scene_.addItem(it)
        self.blocks[spec["id"]] = it
        return it

    def rebuild_wires(self):
        for w in self.wires:
            self.scene_.removeItem(w)
        self.wires = []
        keep = []
        for w in self.diagram["wires"]:
            sb, db = self.blocks.get(w["src"][0]), self.blocks.get(w["dst"][0])
            so = sb and next((o for o in sb.cls.outputs if o.name == w["src"][1]), None)
            di = db and next((i for i in db.cls.inputs if i.name == w["dst"][1]), None)
            if not (so and di):
                continue
            keep.append(w)
            it = WireItem(w, so.kind, self)
            it.probed = ".".join(w["src"]) in self.probed
            it.restyle()
            self.scene_.addItem(it)
            self.wires.append(it)
        self.diagram["wires"][:] = keep
        self.route_all()
        for b in self.blocks.values():
            b.update()

    def is_connected(self, bid, side, port):
        key = "src" if side == "out" else "dst"
        return any(w[key] == [bid, port] for w in self.diagram["wires"])

    def set_probed(self, keys):
        self.probed = set(keys)
        for w in self.wires:
            w.probed = w.key() in self.probed
            w.restyle()

    # ------------------------------------------------ routing
    def ends(self, w):
        """(a, da, b, db): where a wire starts (its source pin, or its junction on the wire it branches from)
        and its destination pin, as points and directions; or None."""
        sb, db = self.blocks[w.wire["src"][0]], self.blocks[w.wire["dst"][0]]
        s, d = sb.pin("out", w.wire["src"][1]), db.pin("in", w.wire["dst"][1])
        if s is None or d is None:
            return None
        a, da = w.junction or ((s[0].x(), s[0].y()), s[1])
        return a, da, (d[0].x(), d[0].y()), d[1]

    def tapped(self, w, by_dst):
        """The wire that w branches from: it drives the input named by w's tap, from the same output."""
        t = w.wire.get("tap")
        p = t and by_dst.get(tuple(t["on"]))
        return p if p is not None and p is not w and p.wire["src"] == w.wire["src"] else None

    def route_all(self):
        lanes = {}
        others = [i.mapRectToScene(i.body()).getCoords() for i in self.blocks.values()]
        by_dst = {tuple(w.wire["dst"]): w for w in self.wires}
        parent = {}
        for w in self.wires:                 # a branch of a branch of ... w would be a loop: drop that tap
            p, seen = self.tapped(w, by_dst), {id(w)}
            while p is not None and id(p) not in seen:
                seen.add(id(p))
                p = self.tapped(p, by_dst)
            parent[id(w)] = self.tapped(w, by_dst) if p is None else None
        depth = {}

        def level(w):
            if id(w) not in depth:
                p = parent[id(w)]
                depth[id(w)] = 0 if p is None else level(p) + 1
            return depth[id(w)]

        for w in sorted(self.wires, key=level):          # the wire a branch taps is routed before it
            old, w.junction = w.junction, None
            p = parent[id(w)]
            e = self.ends(w)                 # from the pins
            new = None
            if e is not None and p is not None and p.pts:
                b = e[2]
                q, horizontal = nearest_on(p.pts, tuple(w.wire["tap"]["at"]))
                w.wire["tap"]["at"] = [clean(q[0]), clean(q[1])]
                if horizontal:               # leave the wire across it, toward the destination
                    d = (0, 1 if b[1] > q[1] else -1) if b[1] != q[1] else (1 if b[0] >= q[0] else -1, 0)
                else:
                    d = (1 if b[0] > q[0] else -1, 0) if b[0] != q[0] else (0, 1 if b[1] >= q[1] else -1)
                new = (q, d)
            w.junction = old
            if (old is None) != (new is None):
                w.prepareGeometryChange()    # the dot's margin comes or goes
            w.junction = new
            if e is None:
                continue
            e = self.ends(w)
            w.setZValue(0.5 if w.junction else 0)
            a, da, b, db = e
            full = w.wire.get("route") is not None and full_coords(w.wire["route"], a, da, b, db)
            if full:                         # moved by hand: its segments stay where they were put
                w.set_points(points_of(full, a, b, da[1] == 0))
                continue
            sb, dbk = self.blocks[w.wire["src"][0]], self.blocks[w.wire["dst"][0]]
            boxes = [i.sceneBoundingRect().getCoords() for i in (sb, dbk)]
            bodies = [i.mapRectToScene(i.body()).getCoords() for i in (sb, dbk)]
            if w.junction:                   # a branch starts at a point, not at a block
                boxes[0] = bodies[0] = (a[0], a[1], a[0], a[1])
            idx = [p.name for p in dbk.cls.inputs].index(w.wire["dst"][1])
            w.set_points(auto_route(a, da, b, db, boxes, bodies, idx,
                                    lambda w=w: lanes.setdefault(w.key(), len(lanes)), others))

    def slide_junction(self, w, sp):
        """Move a branch's junction to the point of its wire nearest sp."""
        w.wire["tap"]["at"] = [sp.x(), sp.y()]
        self.route_all()

    def grab_segment(self, w, sp):
        """The segment of a wire under the scene point sp, with the wire's segment coordinates."""
        e = self.ends(w)
        if e is None or not w.pts:
            return None
        a, da, b, db = e
        full = coords_of(w.pts, da[1] == 0, db[1] == 0)
        j = w.segment_at(sp, points_of(full, a, b, da[1] == 0))
        return None if j is None else SimpleNamespace(j=j, full=full, h=(j % 2 == 0) == (da[1] == 0))

    def drag_segment(self, w, g, sp):
        e = self.ends(w)
        if e is None:
            return
        raw = sp.y() if g.h else sp.x()
        v = snap(raw)
        for c in (along(e[0], g.h), along(e[2], g.h)):   # in line with a pin of the wire wins (pins are off grid)
            if abs(raw - c) < GRID / 2:
                v = c
        w.wire["route"] = [clean(c) for c in moved(g.full, g.j, v, *e)[1:-1]]
        self.route_all()

    def drop_segment(self, w):
        e = self.ends(w)
        full = e and w.wire.get("route") is not None and full_coords(w.wire["route"], *e)
        if full:
            full = simplified(full)
            if len(full) < 2:                # a straight wire: nothing left to keep
                w.wire.pop("route", None)
            else:
                w.wire["route"] = [clean(c) for c in full[1:-1]]
        self.route_all()
        self.changed.emit()

    def block_moved(self, it, delta):
        """Wires moved by hand, and junctions, go along when both of their blocks are dragged together."""
        if not it.isSelected() or (delta.x() == 0 and delta.y() == 0):
            return
        for w in self.wires:
            r, t = w.wire.get("route"), w.wire.get("tap")
            other = self.blocks.get(w.wire["dst"][0])
            if not (r or t) or w.wire["src"][0] != it.spec["id"] or other is None or not other.isSelected():
                continue
            if t:
                t["at"] = [clean(t["at"][0] + delta.x()), clean(t["at"][1] + delta.y())]
            e = self.ends(w)
            if r and e is not None:
                ha = e[1][1] == 0
                w.wire["route"] = [clean(c + (delta.y() if (i % 2 == 1) == ha else delta.x()))
                                   for i, c in enumerate(r)]

    # ------------------------------------------------ selection
    def selection_changed(self):
        sel = self.scene_.selectedItems()
        self.selected.emit(sel[0] if len(sel) == 1 else None)

    def selected_blocks(self):
        return [it for it in self.scene_.selectedItems() if isinstance(it, BlockItem)]

    @staticmethod
    def _forget_routes(wires):
        """Back to automatic routing; True if any wire had been moved by hand."""
        return any([w.wire.pop("route", None) is not None for w in wires])

    def _wires_of(self, blocks):
        ids = {b.spec["id"] for b in blocks}
        return [w for w in self.wires if w.wire["src"][0] in ids or w.wire["dst"][0] in ids]

    def _branched(self, wires):
        """wires, and every wire that branches from them (at any depth)."""
        out, dsts = list(wires), {tuple(w.wire["dst"]) for w in wires}
        grew = True
        while grew:
            grew = False
            for w in self.wires:
                t = w.wire.get("tap")
                if t and tuple(t["on"]) in dsts and tuple(w.wire["dst"]) not in dsts:
                    out.append(w)
                    dsts.add(tuple(w.wire["dst"]))
                    grew = True
        return out

    def rotate_selected(self, deg):
        self._turn(lambda b: b.rotate(deg))

    def mirror_selected(self, vertical):
        self._turn(lambda b: b.mirror(vertical))

    def _turn(self, how):
        blocks = self.selected_blocks()
        if not blocks:
            return
        for b in blocks:
            how(b)
        self._forget_routes(self._branched(self._wires_of(blocks)))   # their pins now point elsewhere
        self.route_all()
        for b in self.blocks.values():
            b.update()
        self.changed.emit()

    def reset_routes(self):
        sel = self.scene_.selectedItems()
        wires = [w for w in sel if isinstance(w, WireItem)] + self._wires_of(self.selected_blocks())
        if self._forget_routes(wires):
            self.route_all()
            self.changed.emit()

    def delete_selected(self):
        sel = self.scene_.selectedItems()
        if not sel:
            return
        removed = [it.wire for it in sel if isinstance(it, WireItem)]
        for it in sel:
            if isinstance(it, BlockItem):
                bid = it.spec["id"]
                self.diagram["blocks"].remove(it.spec)
                removed += [w for w in self.diagram["wires"] if bid in (w["src"][0], w["dst"][0])]
                self.scene_.removeItem(it)
                del self.blocks[bid]
        gone = {id(w) for w in removed}
        self.diagram["wires"][:] = [w for w in self.diagram["wires"] if id(w) not in gone]
        self._reparent(removed)
        self.rebuild_wires()
        self.changed.emit()
        self.selected.emit(None)

    def _reparent(self, removed):
        """Branches of removed wires now branch from what those wires branched from, or start at the pin."""
        gone = {tuple(w["dst"]): w for w in removed}
        for w in self.diagram["wires"]:
            t, seen = w.get("tap"), set()
            while t and tuple(t["on"]) in gone and tuple(t["on"]) not in seen:
                seen.add(tuple(t["on"]))
                up = gone[tuple(t["on"])].get("tap")
                t = {"on": list(up["on"]), "at": t["at"]} if up else None
            if t is not w.get("tap"):        # it starts somewhere else now: route it again
                w.pop("route", None)
            if t:
                w["tap"] = t
            else:
                w.pop("tap", None)

    def connect(self, src, dst, tap=None):
        """src = [block, out port], dst = [block, in port]; an input has one driver. tap: see branch()."""
        old = [w for w in self.diagram["wires"] if w["dst"] == dst]
        self.diagram["wires"][:] = [w for w in self.diagram["wires"] if w["dst"] != dst]
        self._reparent(old)
        new = {"src": src, "dst": dst}
        if tap and tap["on"] != dst:
            new["tap"] = tap
        self.diagram["wires"].append(new)
        self.rebuild_wires()
        self.changed.emit()

    def branch(self, w, q, dst):
        """Wire the input dst from the output that drives wire w, branching from w at its point q."""
        if w.wire["dst"] != dst:
            self.connect(list(w.wire["src"]), dst, {"on": list(w.wire["dst"]), "at": [clean(q[0]), clean(q[1])]})

    # ------------------------------------------------ mouse
    def _pin_under(self, pos):
        sp = self.mapToScene(pos)
        for it in self.scene_.items(QtCore.QRectF(sp.x() - 8, sp.y() - 8, 16, 16)):
            if isinstance(it, BlockItem):
                hit = it.port_at(sp)
                if hit:
                    return it, hit[0], hit[1]
        return None

    def _wire_under(self, pos):
        """The wire under a view point and the point of it nearest there, or None."""
        w = next((it for it in self.items(pos) if isinstance(it, WireItem)), None)
        if w is None or not w.pts:
            return None
        sp = self.mapToScene(pos)
        return w, nearest_on(w.pts, (sp.x(), sp.y()))

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            pos = e.position().toPoint() if hasattr(e, "position") else e.pos()
            hit = self._pin_under(pos)
            tap = None if hit or not e.modifiers() & Qt.KeyboardModifier.ControlModifier else self._wire_under(pos)
            if hit or tap:                   # draw a new wire from a pin, or (Ctrl) a branch from a wire
                kind = hit[2].kind if hit else tap[0].kind
                temp = QtWidgets.QGraphicsPathItem()
                temp.setPen(QtGui.QPen(QtGui.QColor(KIND.get(kind, C["fg"])), 1.5, Qt.PenStyle.DashLine))
                temp.setZValue(3)
                self.scene_.addItem(temp)
                self.drag = SimpleNamespace(pin=hit, tap=tap, temp=temp, start=e.pos())
                e.accept()
                return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self.drag:
            g = self.drag
            if g.pin:
                it, side, port = g.pin
                a, d = it.pin(side, port.name)
                across = d[1] == 0           # leave the pin along its axis
            else:
                (q, horizontal) = g.tap[1]
                a, across = P(*q), not horizontal    # leave the wire across it
            b = self.mapToScene(e.pos())
            path = QtGui.QPainterPath(a)
            if across:                       # turn halfway
                mx = (a.x() + b.x()) / 2
                path.lineTo(mx, a.y())
                path.lineTo(mx, b.y())
            else:
                my = (a.y() + b.y()) / 2
                path.lineTo(a.x(), my)
                path.lineTo(b.x(), my)
            path.lineTo(b)
            if g.tap:
                path.addEllipse(a, 3.5, 3.5)
            g.temp.setPath(path)
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self.drag:
            g, self.drag = self.drag, None
            self.scene_.removeItem(g.temp)
            moved = (e.pos() - g.start).manhattanLength() > 4
            hit = self._pin_under(e.pos())
            add = bool(e.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
            if g.tap:                        # Ctrl on a wire: a click adds it to the plot, a drag branches it
                w, (q, _) = g.tap
                if not moved:
                    self.probe.emit(w.key(), True)
                elif hit and hit[1] == "in":
                    self.branch(w, q, [hit[0].spec["id"], hit[2].name])
                return
            it, side, port = g.pin
            if not moved:
                if side == "out":
                    self.probe.emit(f"{it.spec['id']}.{port.name}", add)
            elif hit and hit[1] != side:
                a = [it.spec["id"], port.name]
                b = [hit[0].spec["id"], hit[2].name]
                self.connect(a, b) if side == "out" else self.connect(b, a)
            elif hit is None and side == "in":      # an input dropped on a wire: branch that wire
                on = self._wire_under(e.pos())
                if on:
                    self.branch(on[0], on[1][0], [it.spec["id"], port.name])
            return
        super().mouseReleaseEvent(e)

    def contextMenuEvent(self, e):
        it = self.itemAt(e.pos())
        if not isinstance(it, (BlockItem, WireItem)):
            return
        if not it.isSelected():
            self.scene_.clearSelection()
            it.setSelected(True)
        m = QtWidgets.QMenu(self)
        acts = (self.edit_actions if isinstance(it, BlockItem)
                else [self.act_reset, None, self.act_delete])
        for a in acts:
            m.addSeparator() if a is None else m.addAction(a)
        m.exec(e.globalPos())

    def wheelEvent(self, e):
        f = 1.0015 ** e.angleDelta().y()
        s = self.transform().m11() * f
        if 0.25 < s < 3:
            self.scale(f, f)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_selected()
            return
        super().keyPressEvent(e)

    def drawBackground(self, p, rect):
        p.fillRect(rect, QtGui.QColor(C["editor"]))
        if self.transform().m11() < 0.5:
            return
        step = GRID * 2
        p.setPen(QtGui.QPen(QtGui.QColor(C["grid"]), 1.5))
        x0, y0 = int(rect.left() // step * step), int(rect.top() // step * step)
        pts = [P(x, y) for x in range(x0, int(rect.right()) + step, step)
               for y in range(y0, int(rect.bottom()) + step, step)]
        p.drawPoints(pts)

    def fit(self):
        r = self.scene_.itemsBoundingRect()
        if not r.isEmpty():
            self.resetTransform()
            self.fitInView(r.adjusted(-40, -40, 40, 40), Qt.AspectRatioMode.KeepAspectRatio)
            if self.transform().m11() > 1.2:
                self.resetTransform()
                self.centerOn(r.center())

    # ------------------------------------------------ drop from the block list
    def dragEnterEvent(self, e):
        if e.mimeData().hasText():
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        e.acceptProposedAction()

    def dropEvent(self, e):
        pos = e.position().toPoint() if hasattr(e, "position") else e.pos()
        self.dropped.emit(e.mimeData().text(), self.mapToScene(pos))
        e.acceptProposedAction()
