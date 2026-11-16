"""PLLSim main window: side bar, diagram + code tabs, signal / phase-noise panel."""
import copy
import inspect
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pllsim import (PLOTTABLE, DIGITAL, TIME, SimError, noise_sources, only_noise, block_params, check, load_block_file,
                    load_diagram, load_library, phase_noise, run, save_diagram)
from pllsim.report import pn_curves, smooth, contribution_runs, save_report, default_path
from theme import C, QSS, TRACE, KIND, parse_eng, fmt_eng
from canvas import Canvas, BlockItem, WireItem
from editor import CodeEditor

Qt = QtCore.Qt
BLOCKS = ROOT / "blocks"
EXAMPLES = ROOT / "examples"
SIM_FIELDS = [("fref", "Reference frequency (Hz)"), ("cycles", "Reference cycles"),
              ("seed", "Random seed"), ("pn_cycles", "Cycles kept for phase noise"),
              ("fmin", "Jitter band start (Hz)"), ("fmax", "Jitter band stop (Hz)")]
SIM_DEFAULT = {"fref": 150e6, "cycles": 200000, "seed": 1, "pn_cycles": 50000,
               "fmin": 10e3, "fmax": 100e6}

TEMPLATE = '''"""Describe the block here (this text is the tooltip on the canvas)."""

inputs = {"x": "voltage"}         # name: kind (time, digital, voltage, current, clock)
outputs = {"y": "voltage"}
params = {"gain": 1.0}            # each one becomes b.gain


def reset(b):
    # before every run: set up state on b (b.sim has fref, tref, n, k, rng)
    pass


def step(b, x):
    # once per reference cycle: one argument per input, one value per output
    return b.gain * x
'''


def first_font(names, fallback):
    try:
        fams = set(QtGui.QFontDatabase.families())
    except TypeError:
        fams = set(QtGui.QFontDatabase().families())
    return next((n for n in names if n in fams), fallback)


def fmt_hz(v):
    """9155.27 -> '9.16 kHz', 75e6 -> '75 MHz'."""
    for scale, unit in ((1e9, "GHz"), (1e6, "MHz"), (1e3, "kHz")):
        if abs(v) >= scale:
            return f"{v / scale:.3g} {unit}"
    return f"{v:.3g} Hz"


def unwrap(doc):
    """Docstring -> paragraphs that the label can wrap itself."""
    doc = inspect.cleandoc(doc or "")
    return re.sub(r"(?<!\n)\n(?!\n)", " ", doc)


def restyle(w, prop, value):
    w.setProperty(prop, value)
    w.style().unpolish(w)
    w.style().polish(w)


def shortcut(seq, parent, slot):
    cls = getattr(QtGui, "QShortcut", None) or QtWidgets.QShortcut
    cls(QtGui.QKeySequence(seq), parent, activated=slot)


def action(menu, text, slot, keys=None):
    a = menu.addAction(text)
    a.triggered.connect(lambda *_: slot())
    if keys:
        a.setShortcut(QtGui.QKeySequence(keys))
    return a


def activity_icon(kind):
    icon = QtGui.QIcon()
    for color, state in ((C["dim"], QtGui.QIcon.State.Off), (C["fg_hi"], QtGui.QIcon.State.On)):
        for mode in (QtGui.QIcon.Mode.Normal, QtGui.QIcon.Mode.Active):
            pm = QtGui.QPixmap(48, 48)
            pm.fill(Qt.GlobalColor.transparent)
            p = QtGui.QPainter(pm)
            p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            pen = QtGui.QPen(QtGui.QColor(color), 3)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            if kind == "blocks":
                p.drawRoundedRect(6, 10, 14, 12, 2, 2)
                p.drawRoundedRect(28, 26, 14, 12, 2, 2)
                path = QtGui.QPainterPath(QtCore.QPointF(20, 16))
                path.lineTo(24, 16)
                path.lineTo(24, 32)
                path.lineTo(28, 32)
                p.drawPath(path)
            else:
                path = QtGui.QPainterPath(QtCore.QPointF(14, 9))
                path.lineTo(38, 24)
                path.lineTo(14, 39)
                path.closeSubpath()
                p.drawPath(path)
            p.end()
            icon.addPixmap(pm, mode, state)
    return icon


class LogFreqAxis(pg.AxisItem):
    """Decade labels 10k, 100k, 1M ... with unlabeled minor ticks (values are log10 f)."""

    def tickValues(self, lo, hi, size):
        d = range(int(np.floor(lo)), int(np.ceil(hi)) + 1)
        major = [x for x in d if lo <= x <= hi]
        minor = [x + np.log10(m) for x in d for m in range(2, 10) if lo <= x + np.log10(m) <= hi]
        return [(1.0, major), (0.1, minor)]

    def tickStrings(self, values, scale, spacing):
        if spacing < 1:
            return [""] * len(values)
        out = []
        for v in values:
            e = int(round(v))
            out.append(f"{10 ** (e % 3)}{['', 'k', 'M', 'G'][e // 3]}" if 0 <= e < 12 else f"1e{e}")
        return out


class Section(QtWidgets.QWidget):
    """Collapsible side-bar section with a VS Code style header."""

    def __init__(self, title, body):
        super().__init__()
        self.title = title
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.head = QtWidgets.QPushButton(objectName="section")
        self.head.clicked.connect(self.toggle)
        lay.addWidget(self.head)
        self.body = body
        lay.addWidget(body)
        self.open = True
        self._label()

    def _label(self):
        self.head.setText(("▾  " if self.open else "▸  ") + self.title)

    def toggle(self):
        self.open = not self.open
        self.body.setVisible(self.open)
        self._label()


class SideInner(QtWidgets.QWidget):
    """Side-bar content that is never squeezed below the height its wrapped text needs."""

    def fit(self):
        lay = self.layout()
        h = lay.totalHeightForWidth(self.width()) if lay.hasHeightForWidth() else lay.totalMinimumSize().height()
        if h != self.minimumHeight():
            self.setMinimumHeight(h)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.fit()


class Library(QtWidgets.QListWidget):
    def __init__(self):
        super().__init__()
        self.setDragEnabled(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def mimeData(self, items):
        m = QtCore.QMimeData()
        m.setText(items[0].data(Qt.ItemDataRole.UserRole))
        return m


def sim_job(d, lib):
    def job(progress, stop):
        r = run(d, lib, progress=progress, stop=stop)
        return r, pn_curves(r, d["sim"])
    return job


def contrib_job(d, lib):
    """The full run, then one run per noise source (others off), then one with no random noise."""
    def job(progress, stop):
        runs = [(None, "all")] + contribution_runs(d, lib)
        total, parts = None, []
        for i, (keep, label) in enumerate(runs):
            if stop():
                break
            dd = d if keep is None else only_noise(d, lib, keep or None)
            r = run(dd, lib, progress=lambda f, i=i: progress((i + f) / len(runs)), stop=stop)
            curves = pn_curves(r, d["sim"])
            if keep is None:
                total = (r, curves)
            elif curves:
                f, L, jit, f0 = next(iter(curves.values()))
                parts.append((label, f, L, jit))
        return total, parts
    return job


def report_job(r, d, lib, path, parts, contrib, name, secs):
    """Save the phase-noise report of a finished run (pllsim/report.py); the component re-runs, if
    any are needed, go to worker processes."""
    def job(progress, stop):
        return save_report(r, d, lib, path, contrib=contrib, parts=parts, name=name, stop=stop,
                           progress=progress, secs=secs)
    return job


class Worker(QtCore.QThread):
    """Runs job(progress, stop) in the background and emits what it returns."""
    progress = QtCore.Signal(float)
    done = QtCore.Signal(object, float)
    failed = QtCore.Signal(str)

    def __init__(self, job):
        super().__init__()
        self.job, self.abort = job, False

    def run(self):
        try:
            t0 = time.time()
            out = self.job(self.progress.emit, lambda: self.abort)
            self.done.emit(out, time.time() - t0)
        except SimError as e:
            self.failed.emit(str(e))
        except Exception:
            self.failed.emit(traceback.format_exc(limit=-2))


class Main(QtWidgets.QMainWindow):
    def __init__(self, path, mono):
        super().__init__()
        self.mono = mono
        self.path, self.dirty = None, False
        self.result, self.probes, self.worker = None, [], None
        self.reports, self.run_id, self.run_inputs = [], 0, None   # report workers; run counter
        self.lib, errors = load_library(BLOCKS)
        self.resize(1500, 920)
        self._build()
        for name, err in errors.items():
            self.log(f"[{name}.py] failed to load:\n{err}", error=True)
        self.open_diagram(path)

    # ================================================================ layout
    def _build(self):
        central = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(central)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        act = QtWidgets.QWidget(objectName="activity")
        act.setFixedWidth(48)
        av = QtWidgets.QVBoxLayout(act)
        av.setContentsMargins(0, 4, 0, 0)
        av.setSpacing(0)
        self.btn_explorer = QtWidgets.QToolButton(objectName="activityBtn", checkable=True, checked=True)
        self.btn_explorer.setIcon(activity_icon("blocks"))
        self.btn_explorer.setIconSize(QtCore.QSize(24, 24))
        self.btn_explorer.setToolTip("Explorer (Ctrl+B)")
        self.btn_explorer.toggled.connect(lambda on: self.sidebar.setVisible(on))
        self.btn_run = QtWidgets.QToolButton(objectName="activityBtn")
        self.btn_run.setIcon(activity_icon("run"))
        self.btn_run.setIconSize(QtCore.QSize(24, 24))
        self.btn_run.setToolTip("Run (F5)")
        self.btn_run.clicked.connect(self.run_sim)
        for b in (self.btn_explorer, self.btn_run):
            b.setFixedSize(48, 48)
            av.addWidget(b)
        av.addStretch(1)
        h.addWidget(act)

        self.split = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        self.split.setHandleWidth(1)
        h.addWidget(self.split, 1)
        self.sidebar = self._sidebar()
        self.split.addWidget(self.sidebar)

        self.vsplit = QtWidgets.QSplitter(Qt.Orientation.Vertical)
        self.vsplit.setHandleWidth(1)
        self.tabs = QtWidgets.QTabWidget(documentMode=True, movable=True)
        self.tabs.tabBar().setDrawBase(False)
        self.canvas = Canvas()
        self.canvas.openCode.connect(self.open_code)
        self.canvas.probe.connect(self.probe)
        self.canvas.changed.connect(self.mark_dirty)
        self.canvas.selected.connect(self.show_props)
        self.canvas.dropped.connect(self.add_block)
        self.tabs.addTab(self.canvas, "diagram")
        self.vsplit.addWidget(self.tabs)
        self.vsplit.addWidget(self._panel())
        self.vsplit.setSizes([560, 340])
        self.split.addWidget(self.vsplit)
        self.split.setSizes([300, 1200])
        self.split.setCollapsible(1, False)
        self.setCentralWidget(central)

        sb = self.statusBar()
        self.status_msg = QtWidgets.QLabel()
        self.status_right = QtWidgets.QLabel()
        self.progress = QtWidgets.QProgressBar(maximum=1000, textVisible=False)
        self.progress.setFixedWidth(160)
        self.progress.hide()
        sb.addWidget(self.status_msg, 1)
        sb.addPermanentWidget(self.progress)
        sb.addPermanentWidget(self.status_right)
        self._menus()

    def _menus(self):
        mb = self.menuBar()
        m = mb.addMenu("File")
        action(m, "New Diagram", self.new_diagram, "Ctrl+N")
        action(m, "Open Diagram…", self.open_dialog, "Ctrl+O")
        action(m, "Save", self.save, "Ctrl+S")
        action(m, "Save Diagram As…", self.save_as, "Ctrl+Shift+S")
        m.addSeparator()
        action(m, "New Block Type…", self.new_block, "Ctrl+Shift+N")
        action(m, "Reload Block Library", self.reload_library)
        m.addSeparator()
        action(m, "Close Tab", lambda: self.close_tab(self.tabs.currentIndex()), "Ctrl+W")
        action(m, "Quit", self.close, "Ctrl+Q")
        m = mb.addMenu("Run")
        action(m, "Run Simulation", self.run_sim, "F5")
        action(m, "Stop", self.stop_sim, "Shift+F5")
        m.addSeparator()
        self.act_report = action(m, "Save Phase-Noise Report After Each Run", lambda: None)
        self.act_report.setCheckable(True)
        self.act_report.setChecked(True)
        self.act_report_contrib = action(m, "Report Includes Noise Components (Extra Runs)", lambda: None)
        self.act_report_contrib.setCheckable(True)
        self.act_report_contrib.setChecked(True)
        m = mb.addMenu("View")
        action(m, "Toggle Side Bar", lambda: self.btn_explorer.toggle(), "Ctrl+B")
        action(m, "Toggle Panel", lambda: self.panel.setVisible(not self.panel.isVisible()), "Ctrl+J")
        action(m, "Fit Diagram", self.canvas.fit, "Ctrl+0")

    def _sidebar(self):
        outer = QtWidgets.QScrollArea(objectName="sidebar")
        outer.setWidgetResizable(True)
        outer.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        outer.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = SideInner(objectName="sidebarInner")
        v = QtWidgets.QVBoxLayout(inner)
        v.setContentsMargins(0, 0, 0, 8)
        v.setSpacing(0)
        v.addWidget(QtWidgets.QLabel("EXPLORER", objectName="sideTitle"))

        # simulation settings
        sim = QtWidgets.QWidget()
        g = QtWidgets.QGridLayout(sim)
        g.setContentsMargins(16, 4, 12, 8)
        g.setVerticalSpacing(4)
        self.sim_edits = {}
        for i, (k, tip) in enumerate(SIM_FIELDS):
            lab = QtWidgets.QLabel(k, objectName="paramName")
            lab.setToolTip(tip)
            ed = QtWidgets.QLineEdit()
            ed.setToolTip(tip)
            ed.editingFinished.connect(lambda k=k, ed=ed: self.set_sim(k, ed))
            g.addWidget(lab, i, 0)
            g.addWidget(ed, i, 1)
            self.sim_edits[k] = ed
        row = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("▶  Run")
        self.run_btn.setToolTip("F5")
        self.run_btn.clicked.connect(self.run_sim)
        self.stop_btn = QtWidgets.QPushButton("Stop", objectName="secondary", enabled=False)
        self.stop_btn.clicked.connect(self.stop_sim)
        row.addWidget(self.run_btn, 1)
        row.addWidget(self.stop_btn)
        g.addLayout(row, len(SIM_FIELDS), 0, 1, 2)
        v.addWidget(Section("SIMULATION", sim))

        # block library
        libw = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(libw)
        lv.setContentsMargins(8, 0, 8, 8)
        self.libview = Library()
        self.libview.itemDoubleClicked.connect(
            lambda it: self.add_block(it.data(Qt.ItemDataRole.UserRole), None))
        lv.addWidget(self.libview)
        lv.addWidget(QtWidgets.QLabel("Double-click or drag onto the diagram.", objectName="hint"))
        row = QtWidgets.QHBoxLayout()
        nb = QtWidgets.QPushButton("New block type…", objectName="secondary")
        nb.clicked.connect(self.new_block)
        rb = QtWidgets.QPushButton("Reload", objectName="secondary")
        rb.clicked.connect(self.reload_library)
        row.addWidget(nb, 1)
        row.addWidget(rb)
        lv.addLayout(row)
        v.addWidget(Section("BLOCK LIBRARY", libw))
        self.fill_library()

        # properties of the selection
        self.props = QtWidgets.QWidget()
        self.props_lay = QtWidgets.QGridLayout(self.props)
        self.props_lay.setContentsMargins(16, 4, 12, 8)
        self.props_lay.setVerticalSpacing(4)
        v.addWidget(Section("PROPERTIES", self.props))
        v.addStretch(1)
        outer.setWidget(inner)
        outer.setMinimumWidth(240)
        return outer

    def _panel(self):
        box = QtWidgets.QWidget(objectName="panelBox")
        v = QtWidgets.QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        self.ptabs = QtWidgets.QTabWidget(objectName="panel", documentMode=True)
        self.ptabs.tabBar().setDrawBase(False)
        self.ptabs.setStyleSheet(f"QTabWidget#panel::pane {{ background: {C['sidebar']}; }}")

        sigbox = QtWidgets.QWidget(objectName="panelBox")
        sv = QtWidgets.QVBoxLayout(sigbox)
        sv.setContentsMargins(8, 4, 0, 0)
        sv.setSpacing(2)
        bar = QtWidgets.QHBoxLayout()
        self.view_btns = {}
        for name in ("Waveform", "Spectrum"):
            btn = QtWidgets.QPushButton(name, objectName="seg", checkable=True)
            btn.clicked.connect(lambda _=False, n=name: self.set_view(n))
            bar.addWidget(btn)
            self.view_btns[name] = btn
        self.view_btns["Waveform"].setChecked(True)
        self.view_btns["Waveform"].setToolTip("Signal vs time (digital and voltage wires)")
        self.view_btns["Spectrum"].setToolTip("Spectrum over the last pn_cycles cycles: phase noise for time wires, "
                                              "noise density for digital and voltage wires")
        bar.addStretch(1)
        sv.addLayout(bar)
        self.sigstack = QtWidgets.QStackedWidget()
        sv.addWidget(self.sigstack, 1)

        self.sigplot = pg.PlotWidget(background=C["sidebar"])
        self.sigplot.showGrid(x=True, y=True, alpha=0.12)
        self.sigplot.setLabel("bottom", "time", units="s")
        self.sigplot.getAxis("left").enableAutoSIPrefix(False)
        self.sigplot.addLegend(offset=(-10, 10), labelTextColor=C["fg"], brush=QtGui.QColor(24, 24, 24, 200))
        self.sigplot.setClipToView(True)
        self.sigplot.setDownsampling(auto=True, mode="peak")
        self.sig_hint = pg.TextItem("Run (F5), then click a wire to plot it. Ctrl+click adds more.",
                                    color=C["dim"], anchor=(0.5, 0.5))
        self.sigplot.addItem(self.sig_hint, ignoreBounds=True)
        self.sigstack.addWidget(self.sigplot)

        self.specplot = self._freq_plot()
        self.spec_hint = pg.TextItem("", color=C["dim"], anchor=(0.5, 0.5))
        self.specplot.addItem(self.spec_hint, ignoreBounds=True)
        self.sigstack.addWidget(self.specplot)
        self.ptabs.addTab(sigbox, "SIGNALS")
        self.sigbox = sigbox

        self.pnbox = QtWidgets.QWidget(objectName="panelBox")
        pv = QtWidgets.QVBoxLayout(self.pnbox)
        pv.setContentsMargins(8, 4, 0, 0)
        pv.setSpacing(2)
        bar = QtWidgets.QHBoxLayout()
        cb = QtWidgets.QPushButton("Contributions", objectName="seg")
        cb.setToolTip("Re-run once per noise source (the others off) and once with no random noise, "
                      "and overlay each one's output phase noise")
        cb.clicked.connect(self.run_contributions)
        clr = QtWidgets.QPushButton("Clear overlays", objectName="seg")
        clr.clicked.connect(self.clear_overlays)
        self.smooth_btn = QtWidgets.QPushButton("Smooth", objectName="seg", checkable=True)
        self.smooth_btn.setToolTip("Average every curve in log-spaced bins: easier to compare, but spurs are flattened")
        self.smooth_btn.toggled.connect(lambda _: self.plot_pn())
        self.linear_btn = QtWidgets.QPushButton("Linear model", objectName="seg", checkable=True)
        self.linear_btn.setToolTip("Overlay the phase-domain linear model of a sampling PLL (lf_vco + sspd or spd, "
                                   "or spd + loop_filter + vco): sampled-data total and each source, and the "
                                   "continuous-time total dotted (pllsim/linear.py)")
        self.linear_btn.toggled.connect(lambda _: self.plot_pn())
        bar.addWidget(cb)
        bar.addWidget(clr)
        bar.addWidget(self.smooth_btn)
        bar.addWidget(self.linear_btn)
        bar.addWidget(QtWidgets.QLabel("   Click a time wire to overlay its phase noise referred to the output "
                                       "(+20·log N); Ctrl+click adds more.", objectName="hint"))
        bar.addStretch(1)
        pv.addLayout(bar)
        self.pnplot = self._freq_plot(legend=(10, -10))      # bottom left: usually empty on a PN plot
        self.pnplot.setLabel("left", "L(f) (dBc/Hz)")
        pv.addWidget(self.pnplot, 1)
        self.ptabs.addTab(self.pnbox, "PHASE NOISE")
        self.pn, self.pn_wires, self.contrib = {}, [], []

        self.logview = QtWidgets.QPlainTextEdit(objectName="log", readOnly=True)
        self.ptabs.addTab(self.logview, "OUTPUT")
        v.addWidget(self.ptabs)
        self.panel = box
        return box

    def _freq_plot(self, legend=(-10, 10)):
        p = pg.PlotWidget(background=C["sidebar"], axisItems={"bottom": LogFreqAxis("bottom")})
        for ax in ("bottom", "left"):
            p.getAxis(ax).enableAutoSIPrefix(False)
        p.setClipToView(True)
        p.setDownsampling(auto=True, mode="peak")     # peak mode keeps spurs
        p.setLogMode(x=True, y=False)
        p.showGrid(x=True, y=True, alpha=0.12)
        p.setLabel("bottom", "offset frequency (Hz)")
        p.addLegend(offset=legend, labelTextColor=C["fg"], brush=QtGui.QColor(24, 24, 24, 200))
        return p

    # ================================================================ library
    def fill_library(self):
        self.libview.clear()
        for name, cls in sorted(self.lib.items()):
            doc = cls.doc
            it = QtWidgets.QListWidgetItem(name)
            it.setData(Qt.ItemDataRole.UserRole, name)
            it.setToolTip(f"{name}.py\n\n{doc}")
            it.setForeground(QtGui.QColor(C["fg"]))
            it.setSizeHint(QtCore.QSize(0, 24))
            self.libview.addItem(it)
        self.libview.setFixedHeight(min(24 * max(self.libview.count(), 1) + 6, 400))

    def reload_library(self):
        self.lib, errors = load_library(BLOCKS)
        for name, err in errors.items():
            self.log(f"[{name}.py] failed to load:\n{err}", error=True)
        self.fill_library()
        self._refresh_types()
        self.status("Block library reloaded." if not errors else "Some block files have errors (see OUTPUT).",
                    "error" if errors else None)

    def _refresh_types(self):
        for it in self.canvas.blocks.values():
            cls = self.lib.get(it.spec["type"])
            if cls is not None and cls is not it.cls:
                it.prepareGeometryChange()
                it.cls = cls
                it.spec["params"] = block_params(cls, it.spec.get("params"))
                it.update()
        self.canvas.lib = self.lib
        self.canvas.rebuild_wires()
        self.show_props(self._selected())

    def new_block(self):
        name, ok = QtWidgets.QInputDialog.getText(self, "New block type",
                                                  "File name (letters, digits, _):", text="my_block")
        name = name.strip()
        if not ok or not name:
            return
        if not name.isidentifier():
            self.status(f"'{name}' is not a valid name.", "error")
            return
        path = BLOCKS / f"{name}.py"
        if path.exists():
            self.status(f"{path.name} already exists; opening it.")
        else:
            path.write_text(TEMPLATE)
        self.reload_library()
        self.open_code(name)

    # ================================================================ diagram
    def new_diagram(self):
        if not self.maybe_save():
            return
        self.load({"sim": dict(SIM_DEFAULT), "blocks": [], "wires": []}, None)

    def open_dialog(self):
        if not self.maybe_save():
            return
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open diagram", str(EXAMPLES), "Diagrams (*.json)")
        if f:
            self.open_diagram(f)

    def open_diagram(self, path):
        try:
            d = load_diagram(path)
        except Exception as e:
            self.status(f"Cannot open {path}: {e}", "error")
            d, path = {"sim": dict(SIM_DEFAULT), "blocks": [], "wires": []}, None
        self.load(d, path)

    def load(self, d, path):
        d.setdefault("sim", {})
        for k, v in SIM_DEFAULT.items():
            d["sim"].setdefault(k, v)
        for b in d["blocks"]:
            if b["type"] in self.lib:
                b["params"] = block_params(self.lib[b["type"]], b.get("params"))
        self.diagram, self.path = d, Path(path) if path else None
        self.result, self.probes = None, []
        self.canvas.load(d, self.lib)
        for k, ed in self.sim_edits.items():
            ed.setText(fmt_eng(d["sim"][k]))
        self.dirty = False
        self._title()
        self.plot_signals()
        self.pn, self.pn_wires, self.contrib = {}, [], []
        self.plot_pn()
        QtCore.QTimer.singleShot(0, self.canvas.fit)
        self.show_props(None)
        self.status(f"Opened {self.path.name}." if self.path else "New diagram.")

    def mark_dirty(self):
        if not self.dirty:
            self.dirty = True
            self._title()

    def _title(self):
        name = self.path.name if self.path else "untitled.json"
        self.setWindowTitle(f"{'● ' if self.dirty else ''}{name} — PLLSim")
        self.tabs.setTabText(0, ("● " if self.dirty else "") + name)
        s = self.diagram["sim"]
        self.status_right.setText(f"{int(s['cycles']):,} cycles   fref {fmt_eng(float(s['fref']))}Hz")

    def save(self):
        w = self.tabs.currentWidget()
        if isinstance(w, CodeEditor):
            self.save_code(w)
        else:
            self.save_diagram()

    def save_diagram(self):
        if self.path is None:
            return self.save_as()
        save_diagram(self.diagram, self.path)
        self.dirty = False
        self._title()
        self.status(f"Saved {self.path.name}.")
        return True

    def save_as(self):
        f, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save diagram",
                                                     str(self.path or EXAMPLES / "untitled.json"),
                                                     "Diagrams (*.json)")
        if not f:
            return False
        self.path = Path(f if f.endswith(".json") else f + ".json")
        return self.save_diagram()

    def maybe_save(self):
        if not self.dirty:
            return True
        r = QtWidgets.QMessageBox.question(
            self, "PLLSim", "Save changes to the diagram?",
            QtWidgets.QMessageBox.StandardButton.Save | QtWidgets.QMessageBox.StandardButton.Discard
            | QtWidgets.QMessageBox.StandardButton.Cancel)
        if r == QtWidgets.QMessageBox.StandardButton.Cancel:
            return False
        return self.save_diagram() if r == QtWidgets.QMessageBox.StandardButton.Save else True

    def add_block(self, type_name, scene_pos):
        cls = self.lib.get(type_name)
        if cls is None:
            return
        ids = {b["id"] for b in self.diagram["blocks"]}
        n = 1
        while f"{type_name}{n}" in ids:
            n += 1
        if scene_pos is None:
            scene_pos = self.canvas.mapToScene(self.canvas.viewport().rect().center())
        spec = {"id": f"{type_name}{n}", "type": type_name, "x": round(scene_pos.x() / 10) * 10,
                "y": round(scene_pos.y() / 10) * 10, "params": dict(cls.params)}
        self.diagram["blocks"].append(spec)
        it = self.canvas.add_block_item(spec)
        self.canvas.scene_.clearSelection()
        it.setSelected(True)
        self.mark_dirty()

    # ================================================================ properties
    def _selected(self):
        sel = self.canvas.scene_.selectedItems()
        return sel[0] if len(sel) == 1 else None

    def _clear_props(self):
        while self.props_lay.count():
            w = self.props_lay.takeAt(0).widget()
            if w:
                w.setParent(None)
                w.deleteLater()

    def show_props(self, item):
        self._clear_props()
        g = self.props_lay
        if isinstance(item, BlockItem):
            spec, cls = item.spec, item.cls
            g.addWidget(QtWidgets.QLabel("id", objectName="paramName"), 0, 0)
            ided = QtWidgets.QLineEdit(spec["id"])
            ided.editingFinished.connect(lambda: self.rename(item, ided))
            g.addWidget(ided, 0, 1)
            for i, (k, v) in enumerate(spec.get("params", {}).items(), 1):
                lab = QtWidgets.QLabel(k, objectName="paramName")
                ed = QtWidgets.QLineEdit(fmt_eng(v))
                ed.setToolTip(f"{k} = {v!r}   (default {cls.params.get(k)!r})")
                ed.editingFinished.connect(lambda k=k, ed=ed, spec=spec: self.set_param(spec, k, ed))
                g.addWidget(lab, i, 0)
                g.addWidget(ed, i, 1)
            n = len(spec.get("params", {})) + 1
            doc = QtWidgets.QLabel(unwrap(cls.doc), objectName="docText", wordWrap=True)
            g.addWidget(doc, n, 0, 1, 2)
            btn = QtWidgets.QPushButton(f"Edit code  ({spec['type']}.py)", objectName="secondary")
            btn.clicked.connect(lambda: self.open_code(spec["type"]))
            g.addWidget(btn, n + 1, 0, 1, 2)
        elif isinstance(item, WireItem):
            w = item.wire
            txt = (f"{'.'.join(w['src'])}  →  {'.'.join(w['dst'])}\nkind: {item.kind}\n"
                   + ("Click to plot, Ctrl+click to add to the plot (Waveform or Spectrum)." if item.kind in PLOTTABLE
                      else "Click for its phase noise (Spectrum view)." if item.kind == TIME
                      else "Current and clock wires cannot be plotted."))
            g.addWidget(QtWidgets.QLabel(txt, objectName="docText", wordWrap=True), 0, 0, 1, 2)
        else:
            g.addWidget(QtWidgets.QLabel("Select a block to edit its parameters.\n"
                                         "Double-click a block (or its { } button) to edit its code.",
                                         objectName="hint", wordWrap=True), 0, 0, 1, 2)
        QtCore.QTimer.singleShot(0, self.sidebar.widget().fit)

    def set_param(self, spec, k, ed):
        old = spec["params"][k]
        try:
            v = ed.text().strip() if isinstance(old, str) else parse_eng(ed.text())
            if isinstance(old, int) and not isinstance(old, bool) and float(v).is_integer():
                v = int(v)
        except ValueError as e:
            restyle(ed, "error", True)
            self.status(str(e), "error")
            return
        restyle(ed, "error", False)
        if v != old:
            spec["params"][k] = v
            self.mark_dirty()
            self.status(f"{spec['id']}.{k} = {v!r}")

    def set_sim(self, k, ed):
        try:
            v = parse_eng(ed.text())
        except ValueError as e:
            restyle(ed, "error", True)
            self.status(str(e), "error")
            return
        restyle(ed, "error", False)
        if k in ("cycles", "seed", "pn_cycles"):
            v = int(v)
        if v != self.diagram["sim"].get(k):
            self.diagram["sim"][k] = v
            self.mark_dirty()
            self._title()

    def rename(self, item, ed):
        old, new = item.spec["id"], ed.text().strip()
        if new == old:
            return
        if not new.isidentifier() or new in self.canvas.blocks:
            restyle(ed, "error", True)
            self.status(f"'{new}' is not a valid, unused name.", "error")
            return
        restyle(ed, "error", False)
        item.spec["id"] = new
        for w in self.diagram["wires"]:
            for end in ("src", "dst"):
                if w[end][0] == old:
                    w[end][0] = new
        self.canvas.blocks[new] = self.canvas.blocks.pop(old)
        self.probes = [new + p[len(old):] if p.startswith(old + ".") else p for p in self.probes]
        self.canvas.rebuild_wires()
        item.update()
        self.mark_dirty()

    # ================================================================ code tabs
    def open_code(self, type_name):
        path = BLOCKS / f"{type_name}.py"
        for i in range(1, self.tabs.count()):
            if self.tabs.widget(i).path == path:
                self.tabs.setCurrentIndex(i)
                return
        if not path.exists():
            self.status(f"{path.name} not found.", "error")
            return
        ed = CodeEditor(path, self.mono)
        ed.document().modificationChanged.connect(lambda m, ed=ed: self._code_title(ed))
        i = self.tabs.addTab(ed, path.name)
        x = QtWidgets.QToolButton(objectName="tabClose", text="×")
        x.setToolTip("Close (Ctrl+W)")
        x.clicked.connect(lambda _=False, ed=ed: self.close_tab(self.tabs.indexOf(ed)))
        self.tabs.tabBar().setTabButton(i, QtWidgets.QTabBar.ButtonPosition.RightSide, x)
        self.tabs.setTabToolTip(i, str(path))
        self.tabs.setCurrentIndex(i)
        ed.setFocus()
        self.status(f"Editing {path.name}. Ctrl+S saves and reloads the block (F5 saves too).")

    def _code_title(self, ed):
        i = self.tabs.indexOf(ed)
        if i >= 0:
            self.tabs.setTabText(i, ("● " if ed.document().isModified() else "") + ed.path.name)

    def save_code(self, ed):
        ed.save()
        try:
            cls = load_block_file(ed.path)
        except Exception as e:
            line = getattr(e, "lineno", None)
            if line is None:
                tb = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == str(ed.path)]
                line = tb[-1].lineno if tb else None
            ed.mark_error(line)
            msg = f"{ed.path.name}{f':{line}' if line else ''}: {type(e).__name__}: {e}"
            self.log(msg, error=True)
            self.status(msg, "error")
            return False
        ed.mark_error(None)
        self.lib[ed.path.stem] = cls
        self.fill_library()
        self._refresh_types()
        self.status(f"Saved {ed.path.name}; block '{cls.name}' reloaded.")
        return True

    def close_tab(self, i):
        if i <= 0:
            return
        ed = self.tabs.widget(i)
        if ed.document().isModified():
            r = QtWidgets.QMessageBox.question(
                self, "PLLSim", f"Save changes to {ed.path.name}?",
                QtWidgets.QMessageBox.StandardButton.Save | QtWidgets.QMessageBox.StandardButton.Discard
                | QtWidgets.QMessageBox.StandardButton.Cancel)
            if r == QtWidgets.QMessageBox.StandardButton.Cancel:
                return
            if r == QtWidgets.QMessageBox.StandardButton.Save:
                self.save_code(ed)
        self.tabs.removeTab(i)

    # ================================================================ run
    def run_sim(self):
        self._start(sim_job, self.sim_done, f"Running {int(self.diagram['sim']['cycles']):,} cycles…")

    def run_contributions(self):
        n = len(noise_sources(self.diagram, self.lib))
        self._start(contrib_job, self.contrib_done,
                    f"Noise contributions: {n + 2} runs of {int(self.diagram['sim']['cycles']):,} cycles…")

    def _start(self, make_job, on_done, message):
        if self.worker:
            return
        for i in range(1, self.tabs.count()):         # run what is on screen
            ed = self.tabs.widget(i)
            if ed.document().isModified() and not self.save_code(ed):
                return
        for it in self.canvas.blocks.values():
            it.error = False
            it.update()
        try:
            check(self.diagram, self.lib)
        except SimError as e:
            return self.sim_failed(str(e))
        self.run_id += 1
        self.run_inputs = (copy.deepcopy(self.diagram), dict(self.lib), self.path, self.run_id)
        self.worker = Worker(make_job(copy.deepcopy(self.run_inputs[0]), self.run_inputs[1]))
        self.worker.progress.connect(lambda f: self.progress.setValue(int(f * 1000)))
        self.worker.done.connect(on_done)
        self.worker.failed.connect(self.sim_failed)
        self.worker.finished.connect(self._worker_end)
        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress.setValue(0)
        self.progress.show()
        self.status(message, "run")
        self.worker.start()

    def stop_sim(self):
        if self.worker:
            self.worker.abort = True

    def _worker_end(self):
        self.worker = None
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress.hide()

    def sim_failed(self, msg):
        self.log(msg, error=True)
        self.status(msg.splitlines()[-1] if msg else "Simulation failed.", "error")
        self.ptabs.setCurrentWidget(self.logview)
        for bid, it in self.canvas.blocks.items():
            if f"block {bid}:" in msg or msg.startswith(f"{bid}.") or msg.startswith(f"{bid}:"):
                it.error = True
                it.update()

    def sim_done(self, payload, secs, contrib=None):
        if payload is None:                         # stopped before the full run finished
            return self.status("Stopped.")
        r, pn = payload
        self.result, self.pn, self.contrib = r, pn, contrib or []
        lines = [f"Run: {r.sim.n:,} cycles in {secs:.1f} s ({r.sim.n * r.sim.tref * 1e3:.3g} ms simulated)"]
        s = self.diagram["sim"]
        for bid, (f, L, jit, f0) in pn.items():
            rbw = f"resolution {fmt_hz(f[1] - f[0])}" if len(f) > 1 else ""
            lines.append(f"  {bid}: {f0 / 1e9:.7f} GHz, {jit * 1e15:.1f} fs rms  ({fmt_hz(float(s['fmin']))} to "
                         f"{fmt_hz(float(s['fmax']))}, {rbw}; raise pn_cycles for finer resolution)")
        for label, f, L, jit in self.contrib:
            lines.append(f"    {label}: {jit * 1e15:.1f} fs rms")
        self.log("\n".join(lines))
        self.plot_pn()
        self.plot_signals()
        self.start_report(r, contrib, secs)
        jit = "  ".join(f"{b} {v[2] * 1e15:.1f} fs" for b, v in pn.items())
        self.status(f"Done in {secs:.1f} s.  {('Jitter: ' + jit) if jit else ''}".strip())

    def contrib_done(self, payload, secs):
        total, parts = payload
        self.log(f"Noise contributions: {len(parts) + 1} runs in {secs:.1f} s")
        self.sim_done(total, secs, parts)
        self.ptabs.setCurrentWidget(self.pnbox)

    def start_report(self, r, parts, secs):
        """Save runs/<diagram>_pn.png for the run that just finished (Run menu toggles).

        parts: the Contributions run's single-source curves, or None after F5 (then, if the toggle is
        on, the component re-runs happen in worker processes while the window stays usable).
        """
        if not self.act_report.isChecked() or self.run_inputs is None:
            return
        d, lib, path, rid = self.run_inputs
        stopped = (self.worker is not None and self.worker.abort) or r.sim.n < int(d["sim"].get("cycles", r.sim.n))
        if parts is not None and len(parts) < len(contribution_runs(d, lib)):
            stopped = True                          # a Contributions run stopped part way
        if stopped:                                 # a truncated run would overwrite the last good report
            self.log("Run stopped: no phase-noise report saved.")
            return
        for w in self.reports:                      # an older report is now stale: abandon it
            w.abort = True
        out = default_path(path) if path else ROOT / "runs" / "untitled_pn.png"
        name = Path(path).stem if path else "untitled"
        contrib = self.act_report_contrib.isChecked()
        w = Worker(report_job(r, d, lib, out, parts, contrib, name, secs))
        w.done.connect(lambda info, t, rid=rid: self.report_done(info, t, rid))
        w.failed.connect(lambda msg: self.log(f"Phase-noise report failed (the run itself is fine):\n{msg}", error=True))
        w.finished.connect(lambda w=w: self.reports.remove(w) if w in self.reports else None)
        self.reports.append(w)
        w.start()

    def report_done(self, info, secs, rid):
        if info is None:                            # abandoned, or no oscillator edges
            return
        comps = ", ".join(f"{lab.replace(' only', '')} {j * 1e15:.1f} fs" for lab, j in info["components"])
        spurs = ", ".join(f"{fs / 1e6:.4g} MHz {p:.1f} dBc" for fs, p, _ in info["spurs"])
        self.log(f"Phase-noise report saved: {info['path']} ({secs:.1f} s)"
                 + ("" if rid == self.run_id else " (from an earlier run)")
                 + (f"\n    components{' (minus the no-noise run)' if info['net'] else ''}: {comps}" if comps else "")
                 + (f"\n    spurs: {spurs}" if spurs else ""))

    def clear_overlays(self):
        self.pn_wires, self.contrib = [], []
        self.plot_pn()

    def plot_pn(self):
        """Oscillator phase noise, plus contributions and referred time-wire overlays."""
        p = self.pnplot
        p.clear()
        p.plotItem.legend.clear()
        if not self.pn:
            p.setTitle("Run (F5) to see the oscillator phase noise.", color=C["dim"], size="9pt")
            return
        r = self.result
        (bid0, (f, L, jit, f0)), *more = self.pn.items()
        n_ratio = f0 / r.sim.fref                   # edges at fref are referred up by this
        s = self.diagram["sim"]
        fmin, fmax = float(s.get("fmin", 10e3)), float(s.get("fmax", 100e6))
        sm = smooth if self.smooth_btn.isChecked() else (lambda a, b: (a, b))
        for i, (label, cf, cL, cj) in enumerate(self.contrib):
            if cj * 1e15 < 1e-3:                    # this run has no noise at all
                continue
            item = p.plot(*sm(cf, cL), pen=pg.mkPen(TRACE[(i + 1) % len(TRACE)], width=1.2),
                          name=f"{label}: {cj * 1e15:.1f} fs")
            item.setZValue(-1)
        for i, key in enumerate(self.pn_wires):
            wf, wL, wj = r.spectrum(key, fmin, fmax)
            pen = pg.mkPen(TRACE[(i + 4) % len(TRACE)], width=1, style=Qt.PenStyle.DashLine)
            p.plot(*sm(wf, wL + 20 * np.log10(n_ratio)), pen=pen,
                   name=f"{key} referred ×N² (+{20 * np.log10(n_ratio):.1f} dB): {wj * 1e15:.1f} fs")
        for i, (bid, (f, L, jit, f0_)) in enumerate(self.pn.items()):
            item = p.plot(*sm(f, L), pen=pg.mkPen(C["fg_hi"] if self.contrib or self.pn_wires else TRACE[i],
                                             width=1.4), name=f"{bid} total: {f0_ / 1e9:.7f} GHz, {jit * 1e15:.1f} fs")
            item.setZValue(1)
        if self.linear_btn.isChecked():
            self.plot_linear(p, fmin, fmax)
        rbw = f"resolution {fmt_hz(f[1] - f[0])}" if len(f) > 1 else ""
        note = "single-source runs (they add exactly only if the loop is linear)" if self.contrib else ""
        if self.smooth_btn.isChecked():
            rbw += " (smoothed: spurs flattened)"
        p.setTitle("   ·   ".join(x for x in [f"{bid0}: {jit * 1e15:.1f} fs", rbw, note] if x),
                   color=C["fg"], size="9pt")

    def plot_linear(self, p, fmin, fmax):
        """Overlay the linear model (pllsim/linear.py) built from the diagram's parameters."""
        from pllsim.linear import from_diagram
        try:
            m = from_diagram(self.diagram, self.lib)
        except Exception as e:                      # not a sampling PLL the model understands
            self.status(f"Linear model: needs lf_vco + sspd/spd + gm (or spd + loop_filter + vco); {e!r}")
            return
        f = np.geomspace(fmin, fmax, 3000)
        fc, pm = m.metrics()
        parts = m.contributions(f, "sd")
        if not parts:
            return
        for i, (src, S) in enumerate(parts.items()):
            p.plot(f, 10 * np.log10(S), pen=pg.mkPen(TRACE[(i + 1) % len(TRACE)], width=1, style=Qt.PenStyle.DashLine),
                   name=f"linear {src}: {m.jitter(S, f) * 1e15:.1f} fs")
        tot = sum(parts.values())
        it = p.plot(f, 10 * np.log10(tot), pen=pg.mkPen(TRACE[7], width=2),
                    name=f"linear total (sampled-data, fc {fc / 1e6:.3g} MHz, PM {pm:.0f}°): {m.jitter(tot, f) * 1e15:.1f} fs")
        it.setZValue(2)
        ct = m.total(f, "ct")
        p.plot(f, 10 * np.log10(ct), pen=pg.mkPen(C["dim"], width=1, style=Qt.PenStyle.DotLine),
               name=f"linear total (continuous-time): {m.jitter(ct, f) * 1e15:.1f} fs")

    def pn_overlay(self, key, add):
        if self.port_kind(key) != TIME:
            self.status(f"{key} is not a time wire. Only edges can be referred to the output phase noise; "
                        "see SIGNALS > Spectrum for other signals.")
            return
        if add:
            self.pn_wires.remove(key) if key in self.pn_wires else self.pn_wires.append(key)
        else:
            self.pn_wires = [key]
        if self.result is None:
            self.status("Run the simulation (F5) first.")
        self.plot_pn()

    # ================================================================ plotting
    def port_kind(self, key):
        bid, port = key.split(".", 1)
        it = self.canvas.blocks.get(bid)
        o = it and next((o for o in it.cls.outputs if o.name == port), None)
        return o.kind if o else None

    def probe(self, key, add):
        if self.ptabs.currentWidget() is self.pnbox:       # clicks overlay on the phase-noise plot
            return self.pn_overlay(key, add)
        kind = self.port_kind(key)
        if kind not in PLOTTABLE + (TIME,):
            self.status(f"{key} is a {kind} signal: only time, digital and voltage wires can be plotted.")
            return
        if kind == TIME and self.view == "Waveform":
            self.set_view("Spectrum", redraw=False)
            self.status(f"{key} is a time wire: showing its phase noise (Spectrum view).")
        if add:
            if key in self.probes:
                self.probes.remove(key)
            else:
                self.probes.append(key)
        else:
            self.probes = [key]
        self.canvas.set_probed(self.probes)
        self.ptabs.setCurrentWidget(self.sigbox)
        self.plot_signals()
        if self.result is None:
            self.status("Run the simulation (F5) to see the signal.")

    view = "Waveform"

    def set_view(self, name, redraw=True):
        self.view = name
        for n, b in self.view_btns.items():
            b.setChecked(n == name)
        self.sigstack.setCurrentWidget(self.sigplot if name == "Waveform" else self.specplot)
        if redraw:
            self.plot_signals()

    UNITS = {DIGITAL: "dBFS/Hz", "voltage": "dBV/Hz", TIME: "dBc/Hz"}

    def plot_spectra(self):
        p = self.specplot
        for it in list(p.listDataItems()):
            p.removeItem(it)
        p.plotItem.legend.clear()
        r = self.result
        keys = [k for k in self.probes if r is not None and k in r.kinds]
        self.spec_hint.setVisible(not keys)
        if not keys:
            p.setLabel("left", "")
            p.setTitle("")
            p.setRange(xRange=(4, 8), yRange=(0, 1), padding=0)
            self.spec_hint.setText("Run (F5), then click a wire. Time wires show phase noise (dBc/Hz),\n"
                                   "digital wires dBFS/Hz (value / full scale), voltage wires dBV/Hz.")
            self.spec_hint.setPos(6, 0.5)
            return
        s = self.diagram["sim"]
        fmin, fmax = float(s.get("fmin", 10e3)), float(s.get("fmax", 100e6))
        units = {self.UNITS[r.kinds[k]] for k in keys}
        p.setLabel("left", units.pop() if len(units) == 1 else "dB/Hz")
        all_time = all(r.kinds[k] == TIME for k in keys)
        p.setLabel("bottom", "offset frequency (Hz)" if all_time else "frequency (Hz)")
        rbw, flat = "", []
        for i, k in enumerate(keys):
            if r.kinds[k] != TIME and np.ptp(r.signals[k][r.k0:]) == 0:
                flat.append(k)                     # constant: no spectrum to show
                continue
            f, y, rms = r.spectrum(k)
            if len(f) < 2:
                continue
            band = r.spectrum(k, fmin, fmax)[2]
            kind = r.kinds[k]
            if kind == TIME:
                name = f"{k}  (phase at fref, {band * 1e15:.1f} fs rms)"
            elif kind == DIGITAL:
                name = f"{k}  (FS {fmt_eng(r.fs[k])}, {band:.3g} FS rms)"
            else:
                name = f"{k}  ({fmt_eng(float(band))}V rms)"
            p.plot(f, y, pen=pg.mkPen(TRACE[i % len(TRACE)], width=1), name=name)
            rbw = f"resolution {fmt_hz(f[1] - f[0])}"
        top = min(fmax, r.sim.fref / 2)
        parts = [f"last {r.sim.n - r.k0:,} cycles", f"rms in {fmt_hz(fmin)} – {fmt_hz(top)}", rbw]
        if flat:
            parts.append(f"constant, no spectrum: {', '.join(flat)}")
        p.setTitle("   ·   ".join(x for x in parts if x), color=C["fg"], size="9pt")
        p.enableAutoRange()

    def plot_signals(self):
        if self.view == "Spectrum":
            return self.plot_spectra()
        p = self.sigplot
        for it in list(p.listDataItems()):
            p.removeItem(it)
        p.plotItem.legend.clear()
        r = self.result
        keys = [k for k in self.probes if r is not None and k in r.signals]
        self.sig_hint.setVisible(not keys)
        if r is not None and self.probes and not keys:
            self.sig_hint.setText("Time wires have no waveform view: see Spectrum for their phase noise.")
        else:
            self.sig_hint.setText("Run (F5), then click a wire to plot it. Ctrl+click adds more.")
        if not keys:
            p.setLabel("left", "")
            p.setRange(xRange=(0, 1), yRange=(0, 1), padding=0)
            self.sig_hint.setPos(0.5, 0.5)
            return
        kinds = {r.kinds[k] for k in keys}
        p.setLabel("left", "value / full scale" if kinds == {DIGITAL} else "V" if kinds == {"voltage"} else "value")
        for i, k in enumerate(keys):
            y = r.normalized(k)
            name = k + (f"  (FS {fmt_eng(r.fs[k])})" if r.kinds[k] == DIGITAL else "  (V)")
            p.plot(r.t[:len(y)], y, pen=pg.mkPen(TRACE[i % len(TRACE)], width=1.2), name=name)
        p.enableAutoRange()

    # ================================================================ misc
    def log(self, text, error=False):
        stamp = time.strftime("%H:%M:%S")
        col = C["error"] if error else C["fg"]
        safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.logview.appendHtml(f'<pre style="color:{col}; margin:0">[{stamp}] {safe}</pre>')

    def status(self, text, state=None):
        self.status_msg.setText(text)
        restyle(self.statusBar(), "state", state or "")

    def closeEvent(self, e):
        if self.worker:
            self.worker.abort = True
            self.worker.wait(3000)
        for w in list(self.reports):                # stops their worker processes too
            w.abort = True
            w.wait(5000)
        for i in range(self.tabs.count() - 1, 0, -1):
            self.tabs.setCurrentIndex(i)
            self.close_tab(i)
            if self.tabs.count() > i:
                e.ignore()
                return
        if not self.maybe_save():
            e.ignore()
            return
        e.accept()


def main(argv):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    ui = first_font(["Segoe UI", "Ubuntu", "Noto Sans", "Cantarell", "DejaVu Sans"], app.font().family())
    mono = first_font(["Cascadia Code", "JetBrains Mono", "Consolas", "DejaVu Sans Mono",
                       "Noto Sans Mono", "Liberation Mono"], "Monospace")
    font = QtGui.QFont(ui)
    font.setPixelSize(13)
    app.setFont(font)
    pal = app.palette()
    pal.setColor(QtGui.QPalette.ColorRole.WindowText, QtGui.QColor(C["fg"]))
    pal.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor(C["sidebar"]))
    pal.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor(C["editor"]))
    pal.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor(C["fg"]))
    pal.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor(C["button2"]))
    pal.setColor(QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor(C["fg"]))
    pal.setColor(QtGui.QPalette.ColorRole.Highlight, QtGui.QColor(C["select"]))
    app.setPalette(pal)
    app.setStyleSheet(QSS.format(mono=mono, **C))
    pg.setConfigOptions(antialias=False, background=C["sidebar"], foreground=C["dim"])
    path = argv[0] if argv else EXAMPLES / "bbpd_dpll.json"
    w = Main(path, mono)
    w.show()
    sys.exit((getattr(app, "exec", None) or app.exec_)())


if __name__ == "__main__":
    main(sys.argv[1:])
