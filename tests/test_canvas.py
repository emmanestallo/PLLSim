"""Checks of the diagram canvas (gui/canvas.py): block rotation and mirroring, automatic wire routes, and wires
moved by hand. It runs the GUI offscreen.

A. Every example routes its wires exactly as before rotation existed (the old router is kept below for this).
B. Two blocks in every pair of the 8 orientations, in four placements: each wire starts and ends on its pins,
   stays orthogonal, leaves its source along the pin and enters its destination against the pin; every pin is
   found by a click on it.
C. Turning a block: four quarter turns, two mirrors, a turn and its reverse give the block back where it was,
   with nothing extra saved; the text side (header) stays on top for 0 and 180.
D. Moving wires: a dragged segment snaps and keeps the wire on its pins; dragging a straight wire puts a jog at
   each pin; dragging it back in line removes the jog; a moved route survives moving one block, follows when
   both blocks move, survives a save and load, and is dropped when its block turns.
E. Junctions: a branch starts on the wire it taps and stays on it when blocks move or the junction slides; a
   branch of a branch; deleting the middle wire hands its branch to the trunk, deleting the trunk sends it
   back to the pin; a save and load keeps them; two taps on each other (a loop) fall back to the pins.

    QT_QPA_PLATFORM=offscreen python3 tests/test_canvas.py
"""
import itertools
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "gui"))
sys.path.insert(0, str(ROOT))
import main as M  # noqa: E402
from canvas import nearest_on  # noqa: E402
from pyqtgraph.Qt import QtCore, QtWidgets  # noqa: E402

P = QtCore.QPointF
O = [(r, f) for r in (0, 90, 180, 270) for f in (False, True)]


class Checks:
    def __init__(self):
        self.ok = True
        self.n = 0

    def __call__(self, name, good, detail=""):
        self.ok &= bool(good)
        self.n += 1
        print(f"{'PASS' if good else 'FAIL'}  {name:72s} {detail}")


def legacy_routes(cv):
    """The router before blocks could turn: outputs leave right, inputs enter left."""
    lanes, out = {}, []
    for w in cv.wires:
        sb, db = cv.blocks[w.wire["src"][0]], cv.blocks[w.wire["dst"][0]]
        a, b = sb.pin_pos("out", w.wire["src"][1]), db.pin_pos("in", w.wire["dst"][1])
        pts = [a]
        if b.x() >= a.x() + 30:
            i = [p.name for p in db.cls.inputs].index(w.wire["dst"][1])
            mx = max(a.x() + 12, b.x() - 16 - 8 * i)
            pts += [P(mx, a.y()), P(mx, b.y())]
        else:
            lane = lanes.setdefault(w.key(), len(lanes))
            y = max(sb.sceneBoundingRect().bottom(), db.sceneBoundingRect().bottom()) + 16 + 10 * lane
            x1, x2 = a.x() + 14 + 6 * lane, b.x() - 14 - 6 * lane
            pts += [P(x1, a.y()), P(x1, y), P(x2, y), P(x2, b.y())]
        pts.append(b)
        out.append([(q.x(), q.y()) for q in pts])
    return out


def wire_problems(cv):
    """Wires that leave their pins, run diagonally, or leave / enter a pin the wrong way."""
    bad = []
    for w in cv.wires:
        a, da, b, db = cv.ends(w)
        p = w.pts
        if p[0] != a or p[-1] != b:
            bad.append((w.key(), "ends"))
        if any(q0[0] != q1[0] and q0[1] != q1[1] for q0, q1 in zip(p, p[1:])):
            bad.append((w.key(), "diagonal"))
        segs = [((q1[0] > q0[0]) - (q1[0] < q0[0]), (q1[1] > q0[1]) - (q1[1] < q0[1]))
                for q0, q1 in zip(p, p[1:]) if q0 != q1]
        if segs and segs[0] != tuple(da):
            bad.append((w.key(), "leaves"))
        if segs and segs[-1] != (-db[0], -db[1]):
            bad.append((w.key(), "enters"))
    return bad


def main():
    app = QtWidgets.QApplication(sys.argv[:1])
    win = M.Main(None, "DejaVu Sans Mono")
    win.show()
    cv = win.canvas
    ck = Checks()

    print("A. examples route as before")
    for f in M.Main.example_files():
        win.open_diagram(f)
        app.processEvents()
        ck(f"{f.stem}: {len(cv.wires)} wires on the old routes",
           [w.pts for w in cv.wires] == legacy_routes(cv) and not wire_problems(cv))

    print("B. every pair of orientations")
    win.load({"sim": dict(M.SIM_DEFAULT), "blocks": [
        {"id": "g", "type": "gm", "x": 0, "y": 0, "params": {}},
        {"id": "f", "type": "divider", "x": 300, "y": 40, "params": {}}],
        "wires": [{"src": ["g", "i"], "dst": ["f", "clk"]}]}, None)
    g, f = cv.blocks["g"], cv.blocks["f"]
    bad, missed = [], []
    for (ra, fa), (rb, fb) in itertools.product(O, O):
        for pos in ((300, 40), (-300, 40), (0, 250), (40, -250)):
            g.set_orientation(ra, fa)
            f.set_orientation(rb, fb)
            f.setPos(*pos)
            cv.route_all()
            bad += [((ra, fa), (rb, fb), pos, x) for x in wire_problems(cv)]
            for it in (g, f):
                for side in ("in", "out"):
                    for port in it.ports(side):
                        hit = it.port_at(it.pin(side, port.name)[0])
                        if not hit or hit[1].name != port.name:
                            missed.append((it.spec["id"], (ra, fa, rb, fb), side, port.name))
    ck("wires on their pins, orthogonal, along the pins (256 cases)", not bad, str(bad[:3]))
    ck("every pin found where it is drawn", not missed, str(missed[:3]))

    print("C. turning a block")
    g.set_orientation(0, False)
    g.setPos(0, 0)
    for _ in range(4):
        g.rotate(90)
    ck("four quarter turns", g.orientation() == (0, False) and g.pos() == P(0, 0))
    g.mirror()
    g.mirror()
    g.mirror(True)
    g.mirror(True)
    g.rotate(90)
    g.rotate(-90)
    ck("two mirrors each way, a turn and back", g.orientation() == (0, False) and g.pos() == P(0, 0))
    ck("nothing saved for the default orientation", "rot" not in g.spec and "flip" not in g.spec)
    g.rotate(90)
    g.mirror()
    ck("saved as rot and flip", (g.spec.get("rot"), g.spec.get("flip")) == (90, True))
    g.set_orientation(0, False)
    g.mirror(True)
    ck("top-bottom mirror = half turn + left-right mirror", g.orientation() == (180, True))
    ins = [g.pin("in", p.name) for p in g.ports("in")]
    ck("mirrored top-bottom: inputs still on the left, pointing left", all(d == (-1, 0) for _, d in ins))
    g.set_orientation(0, True)
    ck("mirrored left-right: inputs on the right, pointing right",
       all(g.pin("in", p.name)[1] == (1, 0) for p in g.ports("in")))
    g.set_orientation(90, False)
    ck("turned clockwise: inputs on top, outputs at the bottom",
       g.pin("in", "v")[1] == (0, -1) and g.pin("out", "i")[1] == (0, 1))
    g.set_orientation(0, False)

    print("D. moving wires")
    win.open_diagram(M.EXAMPLES / "rspll.json")
    app.processEvents()
    st = next(w for w in cv.wires if w.wire["dst"] == ["spd", "ref"])
    (x0, y0), (x1, _) = st.pts[0], st.pts[-1]
    gr = cv.grab_segment(st, P((x0 + x1) / 2, y0))
    cv.drag_segment(st, gr, P((x0 + x1) / 2, y0 + 43))
    cv.drop_segment(st)
    ck("straight wire dragged: a jog at each pin, snapped to the grid",
       st.wire.get("route") == [x0 + 20, 140, x1 - 20] and not wire_problems(cv), str(st.wire.get("route")))
    gr = cv.grab_segment(st, P((x0 + x1) / 2, 140))
    cv.drag_segment(st, gr, P((x0 + x1) / 2, y0))
    cv.drop_segment(st)
    ck("dragged back in line: the jog goes away", "route" not in st.wire and len(st.pts) == 4)

    fb = next(w for w in cv.wires if w.wire["dst"] == ["spd", "div"])
    (px, py), (qx, _) = fb.pts[2], fb.pts[3]
    gr = cv.grab_segment(fb, P((px + qx) / 2, py))
    cv.drag_segment(fb, gr, P((px + qx) / 2, py + 37))
    cv.drop_segment(fb)
    r0 = list(fb.wire["route"])
    ck("feedback wire: its bottom segment moved to y = 230", r0[1] == 230 and not wire_problems(cv), str(r0))
    dst, src = cv.blocks["spd"], cv.blocks["lfvco"]
    dst.setPos(dst.pos() + P(60, 50))
    ck("one block moved: the route stays, the end segments stretch",
       fb.wire["route"] == r0 and not wire_problems(cv))
    cv.scene_.clearSelection()
    dst.setSelected(True)
    src.setSelected(True)
    src.setPos(src.pos() + P(100, 100))
    dst.setPos(dst.pos() + P(100, 100))
    ck("both blocks moved: the route follows",
       fb.wire["route"] == [r0[0] + 100, r0[1] + 100, r0[2] + 100] and not wire_problems(cv), str(fb.wire["route"]))
    cv.scene_.clearSelection()
    with tempfile.TemporaryDirectory() as tmp:
        win.path = Path(tmp) / "moved.json"
        win.save_diagram()
        before = [w.pts for w in cv.wires]
        win.open_diagram(win.path)
        app.processEvents()
        ck("saved and loaded: the same wires", [w.pts for w in cv.wires] == before)
    fb = next(w for w in cv.wires if w.wire["dst"] == ["spd", "div"])
    cv.blocks["spd"].setSelected(True)
    cv.mirror_selected(False)
    ck("block mirrored: its moved wire is routed automatically again",
       "route" not in fb.wire and not wire_problems(cv))

    print("E. junctions")
    blocks = [{"id": "ref", "type": "reference", "x": 0, "y": 0, "params": {}}] + [
        {"id": f"p{i}", "type": "spd", "x": 400, "y": 200 * (i - 1), "params": {}} for i in (1, 2, 3)]
    win.load({"sim": dict(M.SIM_DEFAULT), "blocks": blocks, "wires": [{"src": ["ref", "t"], "dst": ["p1", "ref"]}]},
             None)

    def wire(dst):
        return next((w for w in cv.wires if w.wire["dst"] == dst), None)

    def on_parent(w):
        par = w.wire.get("tap") and wire(w.wire["tap"]["on"])
        return bool(par) and w.junction is not None and nearest_on(par.pts, w.pts[0])[0] == w.pts[0]

    cv.branch(wire(["p1", "ref"]), (250, 42), ["p2", "ref"])
    b2 = wire(["p2", "ref"])
    ck("branch: starts at its junction on the trunk, same output",
       b2.pts[0] == (250, 42) and on_parent(b2) and b2.wire["src"] == ["ref", "t"] and not wire_problems(cv))
    q = b2.pts[1]
    cv.branch(b2, ((b2.pts[0][0] + q[0]) / 2, (b2.pts[0][1] + q[1]) / 2), ["p3", "div"])
    ck("branch of a branch", on_parent(wire(["p3", "div"])) and wire(["p3", "div"]).wire["tap"]["on"] == ["p2", "ref"]
       and not wire_problems(cv))
    cv.blocks["p1"].setPos(cv.blocks["p1"].pos() + P(0, 60))
    ck("trunk's block moved: the junctions stay on their wires",
       on_parent(wire(["p2", "ref"])) and on_parent(wire(["p3", "div"])) and not wire_problems(cv))
    cv.slide_junction(wire(["p2", "ref"]), P(310, 50))
    ck("junction slid along the trunk", wire(["p2", "ref"]).pts[0] == (310, 42) and on_parent(wire(["p2", "ref"])))
    with tempfile.TemporaryDirectory() as tmp:
        win.path = Path(tmp) / "taps.json"
        win.save_diagram()
        before = sorted(tuple(w.pts) for w in cv.wires)
        win.open_diagram(win.path)
        ck("saved and loaded: the same branches", sorted(tuple(w.pts) for w in cv.wires) == before)
    b3 = wire(["p3", "div"])
    g = cv.grab_segment(b3, P(*b3.pts[1]) + (P(*b3.pts[2]) - P(*b3.pts[1])) / 2)
    cv.drag_segment(b3, g, P(*b3.pts[1]) + P(-20, -20))
    cv.drop_segment(b3)
    cv.scene_.clearSelection()
    cv.blocks["p2"].setSelected(True)
    cv.rotate_selected(90)
    ck("block of the middle wire turned: its branch's hand route is dropped",
       "route" not in wire(["p3", "div"]).wire and not wire_problems(cv))
    cv.rotate_selected(-90)
    b3 = wire(["p3", "div"])
    g = cv.grab_segment(b3, P(*b3.pts[1]) + (P(*b3.pts[2]) - P(*b3.pts[1])) / 2)
    cv.drag_segment(b3, g, P(*b3.pts[1]) + P(-20, -20))
    cv.drop_segment(b3)
    had = "route" in b3.wire
    cv.scene_.clearSelection()
    wire(["p2", "ref"]).setSelected(True)
    cv.delete_selected()
    b3 = wire(["p3", "div"])
    ck("middle wire deleted: its branch now taps the trunk", b3.wire["tap"]["on"] == ["p1", "ref"] and on_parent(b3))
    ck("... and its hand route is dropped", had and "route" not in b3.wire and not wire_problems(cv))
    wire(["p1", "ref"]).setSelected(True)
    cv.delete_selected()
    b3 = wire(["p3", "div"])
    ck("trunk deleted: the branch starts at the output pin", "tap" not in b3.wire and b3.junction is None
       and not wire_problems(cv))
    win.load({"sim": dict(M.SIM_DEFAULT), "blocks": blocks, "wires": [
        {"src": ["ref", "t"], "dst": ["p1", "ref"], "tap": {"on": ["p2", "ref"], "at": [250, 42]}},
        {"src": ["ref", "t"], "dst": ["p2", "ref"], "tap": {"on": ["p1", "ref"], "at": [250, 42]}}]}, None)
    ck("two taps on each other: both start at the pin", all(w.junction is None for w in cv.wires)
       and not wire_problems(cv))

    print(f"{ck.n} checks: " + ("all passed" if ck.ok else "FAILURES"))
    return 0 if ck.ok else 1


if __name__ == "__main__":
    sys.exit(main())
