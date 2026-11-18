"""Block diagram canvas: blocks, ports, orthogonal wires.

Drag from a pin to another pin to wire them. Click a wire (or an output pin) to plot it,
Ctrl+click to add it to the plot. Double-click a block, or click its { } button, to edit
its code. Delete removes the selection. Wheel zooms, dragging the background pans.
"""
from types import SimpleNamespace

from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from pllsim import PLOTTABLE, TIME
from icons import draw_icon, icon_color
from theme import C, KIND

Qt = QtCore.Qt
P = QtCore.QPointF
GRID = 10


def snap(v):
    return round(v / GRID) * GRID


class BlockItem(QtWidgets.QGraphicsObject):
    W, HEAD, ROW = 170, 28, 20

    def __init__(self, spec, cls, canvas):
        super().__init__()
        self.spec, self.cls, self.canvas = spec, cls, canvas
        self.setFlags(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsMovable
                      | QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
                      | QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setPos(spec.get("x", 0), spec.get("y", 0))
        self.setZValue(1)
        self.setAcceptHoverEvents(True)
        self.hover_pin = None
        self.error = False

    # geometry
    def height(self):
        return self.HEAD + self.ROW * max(len(self.cls.inputs), len(self.cls.outputs), 1) + 8

    def boundingRect(self):
        return QtCore.QRectF(-6, -2, self.W + 12, self.height() + 4)

    def code_rect(self):
        return QtCore.QRectF(self.W - 30, 4, 24, self.HEAD - 8)

    def pin_local(self, side, i):
        return P(0 if side == "in" else self.W, self.HEAD + self.ROW * (i + 0.5) + 4)

    def pin_pos(self, side, name):
        ports = self.cls.inputs if side == "in" else self.cls.outputs
        i = next((j for j, p in enumerate(ports) if p.name == name), None)
        return None if i is None else self.mapToScene(self.pin_local(side, i))

    def port_at(self, scene_pt, tol=8):
        """(side, port) of the pin under a scene point, or None."""
        lp = self.mapFromScene(scene_pt)
        for side, ports in (("in", self.cls.inputs), ("out", self.cls.outputs)):
            for i, p in enumerate(ports):
                d = lp - self.pin_local(side, i)
                if abs(d.x()) <= tol and abs(d.y()) <= self.ROW / 2:
                    return side, p
        return None

    # drawing
    def paint(self, p, opt, widget=None):
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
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
            p.fillRect(cr, QtGui.QColor(255, 255, 255, 25))
        p.setPen(QtGui.QColor(C["accent"] if self.hover_pin == "code" else C["muted"]))
        f.setPixelSize(11)
        f.setBold(True)
        p.setFont(f)
        p.drawText(cr, int(Qt.AlignmentFlag.AlignCenter), "{ }")

        f.setBold(False)
        f.setPixelSize(11)
        p.setFont(f)
        # the block's icon, centred in the body between the input and output labels
        fm = QtGui.QFontMetricsF(f)
        lw = max((fm.horizontalAdvance(self.in_label(q)) for q in self.cls.inputs), default=-10.0)
        rw = max((fm.horizontalAdvance(self.out_label(q)) for q in self.cls.outputs), default=-10.0)
        draw_icon(p, self.spec["type"], QtCore.QRectF(16 + lw, self.HEAD + 2, self.W - 32 - lw - rw,
                                                      self.height() - self.HEAD - 5), icon_color(self.cls))
        for side, ports in (("in", self.cls.inputs), ("out", self.cls.outputs)):
            for i, port in enumerate(ports):
                c = self.pin_local(side, i)
                col = QtGui.QColor(KIND.get(port.kind, C["pin"]))
                hot = self.hover_pin == (side, port.name)
                p.setPen(QtGui.QPen(col, 1.5))
                p.setBrush(col if hot or self.canvas.is_connected(self.spec["id"], side, port.name)
                           else QtGui.QColor(C["block_bg"]))
                p.drawEllipse(c, 4.5 if hot else 3.5, 4.5 if hot else 3.5)
                p.setPen(QtGui.QColor(C["fg"]))
                if side == "in":
                    p.drawText(QtCore.QRectF(10, c.y() - 9, self.W / 2, 18),
                               int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self.in_label(port))
                else:
                    p.drawText(QtCore.QRectF(self.W / 2 - 10, c.y() - 9, self.W / 2, 18),
                               int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight), self.out_label(port))

    @staticmethod
    def in_label(port):
        return port.name + (" z⁻¹" if getattr(port, "delay", False) else "")

    @staticmethod
    def out_label(port):
        return ("z⁻¹ " if getattr(port, "registered", False) else "") + port.name

    # interaction
    def hoverMoveEvent(self, e):
        hp = self.port_at(e.scenePos())
        hp = (hp[0], hp[1].name) if hp else ("code" if self.code_rect().contains(e.pos()) else None)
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
        if e.button() == Qt.MouseButton.LeftButton and self.code_rect().contains(e.pos()):
            self.canvas.openCode.emit(self.spec["type"])
            e.accept()
            return
        super().mousePressEvent(e)

    def mouseDoubleClickEvent(self, e):
        self.canvas.openCode.emit(self.spec["type"])

    def itemChange(self, change, value):
        if change == QtWidgets.QGraphicsItem.GraphicsItemChange.ItemPositionChange:
            return P(snap(value.x()), snap(value.y()))
        if change == QtWidgets.QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self.spec["x"], self.spec["y"] = self.pos().x(), self.pos().y()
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

    def shape(self):
        s = QtGui.QPainterPathStroker()
        s.setWidth(10)
        return s.createStroke(self.path())

    def hoverEnterEvent(self, e):
        self.hot = True
        self.restyle()
        plot = ("click to plot, Ctrl+click to add" if self.kind in PLOTTABLE
                else "click for its phase noise" if self.kind == TIME else "not plottable")
        self.setToolTip(f"{'.'.join(self.wire['src'])} → {'.'.join(self.wire['dst'])}  ({self.kind}; {plot})")

    def hoverLeaveEvent(self, e):
        self.hot = False
        self.restyle()

    def mousePressEvent(self, e):
        add = bool(e.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
        self.canvas.probe.emit(self.key(), add)
        super().mousePressEvent(e)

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
        self.drag = None          # (block item, side, port, temp path item, press pos)
        self.probed = set()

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
    def route_all(self):
        lanes = {}
        for w in self.wires:
            sb, db = self.blocks[w.wire["src"][0]], self.blocks[w.wire["dst"][0]]
            a, b = sb.pin_pos("out", w.wire["src"][1]), db.pin_pos("in", w.wire["dst"][1])
            if a is None or b is None:
                continue
            pts = [a]
            if b.x() >= a.x() + 30:          # forward: turn just before the destination
                i = [p.name for p in db.cls.inputs].index(w.wire["dst"][1])
                mx = max(a.x() + 12, b.x() - 16 - 8 * i)
                pts += [P(mx, a.y()), P(mx, b.y())]
            else:                            # feedback: go around below both blocks
                lane = lanes.setdefault(w.key(), len(lanes))
                y = max(sb.sceneBoundingRect().bottom(), db.sceneBoundingRect().bottom()) + 16 + 10 * lane
                x1, x2 = a.x() + 14 + 6 * lane, b.x() - 14 - 6 * lane
                pts += [P(x1, a.y()), P(x1, y), P(x2, y), P(x2, b.y())]
            pts.append(b)
            path = QtGui.QPainterPath(pts[0])
            for q in pts[1:]:
                path.lineTo(q)
            w.setPath(path)

    # ------------------------------------------------ selection
    def selection_changed(self):
        sel = self.scene_.selectedItems()
        self.selected.emit(sel[0] if len(sel) == 1 else None)

    def delete_selected(self):
        sel = self.scene_.selectedItems()
        if not sel:
            return
        for it in sel:
            if isinstance(it, WireItem) and it.wire in self.diagram["wires"]:
                self.diagram["wires"].remove(it.wire)
            elif isinstance(it, BlockItem):
                bid = it.spec["id"]
                self.diagram["blocks"].remove(it.spec)
                self.diagram["wires"][:] = [w for w in self.diagram["wires"]
                                            if w["src"][0] != bid and w["dst"][0] != bid]
                self.scene_.removeItem(it)
                del self.blocks[bid]
        self.rebuild_wires()
        self.changed.emit()
        self.selected.emit(None)

    def connect(self, src, dst):
        """src = [block, out port], dst = [block, in port]; an input has one driver."""
        self.diagram["wires"][:] = [w for w in self.diagram["wires"] if w["dst"] != dst]
        self.diagram["wires"].append({"src": src, "dst": dst})
        self.rebuild_wires()
        self.changed.emit()

    # ------------------------------------------------ mouse
    def _pin_under(self, pos):
        sp = self.mapToScene(pos)
        for it in self.scene_.items(QtCore.QRectF(sp.x() - 8, sp.y() - 8, 16, 16)):
            if isinstance(it, BlockItem):
                hit = it.port_at(sp)
                if hit:
                    return it, hit[0], hit[1]
        return None

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            hit = self._pin_under(e.position().toPoint() if hasattr(e, "position") else e.pos())
            if hit:
                temp = QtWidgets.QGraphicsPathItem()
                temp.setPen(QtGui.QPen(QtGui.QColor(KIND.get(hit[2].kind, C["fg"])), 1.5,
                                       Qt.PenStyle.DashLine))
                temp.setZValue(3)
                self.scene_.addItem(temp)
                self.drag = (*hit, temp, e.pos())
                e.accept()
                return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self.drag:
            it, side, port, temp, _ = self.drag
            a = it.pin_pos(side, port.name)
            b = self.mapToScene(e.pos())
            mx = (a.x() + b.x()) / 2
            path = QtGui.QPainterPath(a)
            path.lineTo(mx, a.y())
            path.lineTo(mx, b.y())
            path.lineTo(b)
            temp.setPath(path)
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self.drag:
            it, side, port, temp, start = self.drag
            self.drag = None
            self.scene_.removeItem(temp)
            moved = (e.pos() - start).manhattanLength() > 4
            hit = self._pin_under(e.pos())
            if not moved:
                if side == "out":
                    add = bool(e.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
                    self.probe.emit(f"{it.spec['id']}.{port.name}", add)
            elif hit and hit[1] != side:
                a = [it.spec["id"], port.name]
                b = [hit[0].spec["id"], hit[2].name]
                self.connect(a, b) if side == "out" else self.connect(b, a)
            return
        super().mouseReleaseEvent(e)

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
        col = QtGui.QColor(255, 255, 255, 22)
        p.setPen(QtGui.QPen(col, 1.5))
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
