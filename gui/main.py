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
from pllsim.report import (pn_curves, analyze, draw, save_figure, default_path, comp_name, contribution_runs,
                           linear_source, DETERMINISTIC)
from theme import C, QSS, TRACE, KIND, parse_eng, fmt_eng, set_theme, theme
from canvas import Canvas, BlockItem, WireItem
from icons import library_icon
from editor import CodeEditor

Qt = QtCore.Qt
BLOCKS = ROOT / "blocks"
EXAMPLES = ROOT / "examples"
SIM_FIELDS = [("fref", "Reference frequency (Hz)"), ("cycles", "Reference cycles"),
              ("seed", "Random seed"), ("pn_cycles", "Cycles kept for phase noise"),
              ("fmin", "Jitter band start (Hz)"), ("fmax", "Jitter band stop (Hz)")]
EXAMPLE_INFO = {     # shown in the EXAMPLES section; any other examples/*.json is listed by its name
    "bbpd_dpll": "Bang-bang DPLL (thesis model): DTC, BBPD, gear-shifting DLF, DCO, MASH 1-1, LMS DTC gain",
    "spd_pll": "Sampling PD, gm, type-II loop filter, VCO, divider (cycle-average blocks)",
    "sspll": "Sub-sampling PLL: the reference samples the VCO, gm pulsed for T/10, exact loop filter + VCO",
    "rspll": "Reference-sampling PLL: the divider edge samples a reference sine, gm held for the period",
    "rspll_frac": "Fractional-N reference sampling: MASH 1-1 divider, DTC with INL, spur at 300 kHz in band",
    "rspll_frac_slope": "rspll_frac with a slope sampling PD: an RC ramp started by the DTC edge, sampled by the "
                        "divider; the LMS takes its sign from the PD's comparator",
    "bbpd_dpll_rr": "Bang-bang DPLL with DTC range reduction: half-period divider, 47 % duty DCO, LMS for gain, "
                    "2nd/3rd-order INL and duty cycle",
}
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


def sim_job(d, lib, out=None, name="diagram"):
    """The run, then every noise contribution: one re-run per noise source and one with no random
    noise, in worker processes (pllsim/report.py), with the linear model and the spurs. Saves the
    figure to out (if given) when nothing was stopped.

    Returns (result, {block: phase noise}, report, saved path or exception or None, complete).
    """
    def job(progress, stop):
        t0 = time.time()
        r = run(d, lib, progress=lambda f: progress(0.5 * f), stop=stop)
        secs = time.time() - t0
        curves = pn_curves(r, d["sim"])
        full = r.sim.n >= int(d["sim"].get("cycles", r.sim.n)) and not stop()
        rep, saved = None, None
        if curves:
            rep = analyze(r, d, lib, contrib=full, name=name, secs=secs, stop=stop,
                          progress=lambda f: progress(0.5 + 0.5 * f)) if full else None
            if rep is None:                     # stopped: the total alone, nothing saved
                rep, full = analyze(r, d, lib, contrib=False, name=name, secs=secs), False
            elif out is not None:
                try:
                    saved = save_figure(rep, out)
                except Exception as e:          # the run's result stands either way
                    saved = e
        return r, curves, rep, saved, full
    return job


class PlotWindow(QtWidgets.QMainWindow):
    """The phase-noise figure of the last run in its own window, like a MATLAB figure: an independent
    top-level window that pops up after each run, showing pllsim.report.draw() on a white background
    (the same figure as runs/<diagram>_pn.png), with matplotlib's zoom/pan/save toolbar."""

    def __init__(self):
        super().__init__()
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        self.setWindowTitle("Phase noise")
        self.setStyleSheet("* { color: #1f1f1f; } QMainWindow, QWidget { background: #ffffff; }"
                           " QToolBar { background: #f3f3f3; border: none; spacing: 4px; }")
        self.fig = Figure(figsize=(10.5, 5.2), dpi=100, facecolor="white")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.addToolBar(NavigationToolbar2QT(self.canvas, self))
        self.setCentralWidget(self.canvas)
        self.resize(1250, 680)

    def show_report(self, rep, overlays=(), smooth=False, linear=True):
        self.setWindowTitle(f"Phase noise: {rep['name']} ({rep['bid']}, {rep['jit'] * 1e15:.1f} fs)")
        draw(self.fig, rep, overlays=overlays, smooth_total=smooth, show_linear=linear)
        self.canvas.draw_idle()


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
        self.log_lines = []                         # (time, text, error) of OUTPUT, redrawn on a theme switch
        self.rep, self.pnwin, self.run_id, self.run_inputs = None, None, 0, None
        self.lib, errors = load_library(BLOCKS)
        self.resize(1500, 920)
        self._build()
        for name, err in errors.items():
            self.log(f"[{name}.py] failed to load:\n{err}", error=True)
        if path:
            self.open_diagram(path)
        else:                                       # start empty: pick an example or build a diagram
            self.load({"sim": dict(SIM_DEFAULT), "blocks": [], "wires": []}, None)
            self.status("New diagram. Open one from EXAMPLES (or File > Open Example), "
                        "or drag blocks from the BLOCK LIBRARY.")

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
        ex = m.addMenu("Open Example")
        for f in self.example_files():
            action(ex, f.stem, lambda f=f: self.open_example(f))
        action(m, "Save", self.save, "Ctrl+S")
        action(m, "Save Diagram As…", self.save_as, "Ctrl+Shift+S")
        m.addSeparator()
        action(m, "New Block Type…", self.new_block, "Ctrl+Shift+N")
        action(m, "Reload Block Library", self.reload_library)
        m.addSeparator()
        action(m, "Close Tab", lambda: self.close_tab(self.tabs.currentIndex()), "Ctrl+W")
        action(m, "Quit", self.close, "Ctrl+Q")
        m = mb.addMenu("Edit")                      # the canvas's actions: selected blocks and wires
        for a in self.canvas.edit_actions:
            m.addSeparator() if a is None else m.addAction(a)
        m = mb.addMenu("Run")
        action(m, "Run Simulation", self.run_sim, "F5")
        action(m, "Stop", self.stop_sim, "Shift+F5")
        m.addSeparator()
        self.act_report = action(m, "Save the Phase-Noise Figure (runs/<diagram>_pn.png) After Each Run",
                                 lambda: None)
        self.act_report.setCheckable(True)
        self.act_report.setChecked(True)
        m = mb.addMenu("View")
        action(m, "Phase-Noise Window", self.show_plot_window, "Ctrl+Shift+P")
        action(m, "Toggle Side Bar", lambda: self.btn_explorer.toggle(), "Ctrl+B")
        action(m, "Toggle Panel", lambda: self.panel.setVisible(not self.panel.isVisible()), "Ctrl+J")
        action(m, "Fit Diagram", self.canvas.fit, "Ctrl+0")
        m.addSeparator()
        tm = m.addMenu("Theme")
        group = QtGui.QActionGroup(self) if hasattr(QtGui, "QActionGroup") else QtWidgets.QActionGroup(self)
        self.theme_acts = {}
        for name, label in (("dark", "Dark"), ("white", "White")):
            a = action(tm, label, lambda n=name: self.switch_theme(n))
            a.setCheckable(True)
            a.setChecked(theme() == name)
            group.addAction(a)
            self.theme_acts[name] = a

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

        # predesigned examples
        exw = QtWidgets.QWidget()
        ev = QtWidgets.QVBoxLayout(exw)
        ev.setContentsMargins(8, 0, 8, 8)
        self.exview = QtWidgets.QListWidget(objectName="library")
        for f in self.example_files():
            it = QtWidgets.QListWidgetItem(f.stem)
            it.setData(Qt.ItemDataRole.UserRole, str(f))
            it.setToolTip(EXAMPLE_INFO.get(f.stem, f.name))
            self.exview.addItem(it)
        self.exview.setFixedHeight(min(6, max(1, self.exview.count())) * 24 + 6)
        self.exview.itemActivated.connect(lambda it: self.open_example(it.data(Qt.ItemDataRole.UserRole)))
        self.ex_hint = QtWidgets.QLabel("Double-click to open an example.", objectName="hint", wordWrap=True)
        self.exview.currentItemChanged.connect(
            lambda it, _: self.ex_hint.setText(EXAMPLE_INFO.get(it.text(), it.text()) if it else ""))
        ev.addWidget(self.exview)
        ev.addWidget(self.ex_hint)
        v.addWidget(Section("EXAMPLES", exw))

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
        self.sigplot.addLegend(offset=(-10, 10), labelTextColor=C["fg"], brush=QtGui.QColor(C["legend"]))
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
        win = QtWidgets.QPushButton("Plot window", objectName="seg")
        win.setToolTip("Show the phase-noise figure of the last run (View > Phase-Noise Window, Ctrl+Shift+P)")
        win.clicked.connect(self.show_plot_window)
        clr = QtWidgets.QPushButton("Clear overlays", objectName="seg")
        clr.clicked.connect(self.clear_overlays)
        self.smooth_btn = QtWidgets.QPushButton("Smooth total", objectName="seg", checkable=True)
        self.smooth_btn.setToolTip("Average the total in log-spaced bins in the plot window (spurs are flattened)")
        self.smooth_btn.toggled.connect(lambda _: self.plot_pn())
        self.linear_btn = QtWidgets.QPushButton("Linear model", objectName="seg", checkable=True)
        self.linear_btn.setChecked(True)
        self.linear_btn.setToolTip("Overlay the phase-domain linear model of a sampling PLL in the plot window "
                                   "(pllsim/linear.py)")
        self.linear_btn.toggled.connect(lambda _: self.plot_pn())
        for b in (win, clr, self.smooth_btn, self.linear_btn):
            bar.addWidget(b)
        bar.addWidget(QtWidgets.QLabel("   Every run also re-runs each noise source alone. Click a time wire to overlay "
                                       "its phase noise, referred to the output (+20·log N), in the plot window; "
                                       "Ctrl+click adds more.", objectName="hint"))
        bar.addStretch(1)
        pv.addLayout(bar)
        self.metrics = QtWidgets.QTextBrowser(objectName="metrics")
        self.metrics.setOpenExternalLinks(False)
        self.metrics.setStyleSheet(f"QTextBrowser#metrics {{ background: {C['sidebar']}; color: {C['fg']}; "
                                   f"border: none; }}")
        pv.addWidget(self.metrics, 1)
        self.ptabs.addTab(self.pnbox, "METRICS")
        self.pn, self.pn_wires = {}, []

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
        p.addLegend(offset=legend, labelTextColor=C["fg"], brush=QtGui.QColor(C["legend"]))
        return p

    # ================================================================ library
    def fill_library(self):
        self.libview.clear()
        self.libview.setIconSize(QtCore.QSize(40, 16))
        for name, cls in sorted(self.lib.items()):
            doc = cls.doc
            it = QtWidgets.QListWidgetItem(name)
            it.setData(Qt.ItemDataRole.UserRole, name)
            it.setToolTip(f"{name}.py\n\n{doc}")
            it.setForeground(QtGui.QColor(C["fg"]))
            it.setIcon(library_icon(name, cls))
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

    @staticmethod
    def example_files():
        return sorted(EXAMPLES.glob("*.json"))

    def open_example(self, path):
        if not self.maybe_save():
            return
        self.open_diagram(path)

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
        self.pn, self.pn_wires, self.rep = {}, [], None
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
            if w.get("tap") and w["tap"]["on"][0] == old:
                w["tap"]["on"][0] = new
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
        out = None
        if self.act_report.isChecked():
            out = default_path(self.path) if self.path else ROOT / "runs" / "untitled_pn.png"
        name = self.path.stem if self.path else "untitled"
        n = len(contribution_runs(self.diagram, self.lib))
        self._start(lambda d, lib: sim_job(d, lib, out, name), self.sim_done,
                    f"Running {int(self.diagram['sim']['cycles']):,} cycles, then {n} noise-contribution runs…")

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

    def sim_done(self, payload, secs):
        if payload is None:
            return self.status("Stopped.")
        r, pn, rep, saved, full = payload
        self.result, self.pn, self.rep = r, pn, rep
        lines = [f"Run: {r.sim.n:,} cycles ({r.sim.n * r.sim.tref * 1e3:.3g} ms simulated), {secs:.1f} s"
                 + (" with the noise contributions" if full else " (stopped)")]
        for bid, (f, L, jit, f0) in pn.items():
            lines.append(f"  {bid}: {f0 / 1e9:.7f} GHz, {jit * 1e15:.1f} fs rms "
                         f"({fmt_hz(rep['fmin'])} to {fmt_hz(rep['fmax'])})" if rep else f"  {bid}: {jit * 1e15:.1f} fs")
        if rep and rep["comps"]:
            lines.append("  components" + (" (each minus the deterministic noise)" if rep["net"] else "") + ": "
                         + ", ".join(f"{comp_name(c)} {c['jit'] * 1e15:.1f} fs" for c in rep["comps"])
                         + f"; root sum sq. {rep['rss'] * 1e15:.1f} fs")
        if rep and rep["spurs"]:
            lines.append("  spurs: " + ", ".join(f"{fmt_hz(fs)} {p:.1f} dBc" for fs, p, _ in rep["spurs"]))
        if not full:
            lines.append("  stopped: noise contributions skipped, no figure saved")
        elif isinstance(saved, Exception):
            lines.append(f"  the figure could not be saved: {type(saved).__name__}: {saved}")
        elif saved:
            lines.append(f"  figure saved: {saved}")
        self.saved = saved if full and not isinstance(saved, Exception) else None
        self.log("\n".join(lines))
        self.plot_pn(raise_window=True)
        self.plot_signals()
        self.ptabs.setCurrentWidget(self.pnbox)
        jit = "  ".join(f"{b} {v[2] * 1e15:.1f} fs" for b, v in pn.items())
        self.status(f"Done in {secs:.1f} s.  {('Jitter: ' + jit) if jit else ''}".strip())

    def clear_overlays(self):
        self.pn_wires = []
        self.plot_pn()

    def show_plot_window(self):
        if self.rep is None:
            return self.status("Run the simulation (F5) first: the phase noise opens in its own window.")
        self.plot_pn(raise_window=True)

    def plot_window(self):
        if self.pnwin is None:
            self.pnwin = PlotWindow()
        return self.pnwin

    def plot_pn(self, raise_window=False):
        """The metrics panel, and the figure in the plot window (with time-wire overlays)."""
        self.show_metrics()
        rep, r = self.rep, self.result
        if rep is None:
            return
        n_ratio = rep["f0"] / r.sim.fref
        overlays = []
        for key in self.pn_wires:
            wf, wL, wj = r.spectrum(key, rep["fmin"], rep["fmax"])
            overlays.append((f"{key} referred ×N² (+{20 * np.log10(n_ratio):.1f} dB): {wj * 1e15:.1f} fs",
                             wf, wL + 20 * np.log10(n_ratio)))
        win = self.plot_window()
        win.show_report(rep, overlays, smooth=self.smooth_btn.isChecked(), linear=self.linear_btn.isChecked())
        if raise_window or not win.isVisible():
            win.show()
            win.raise_()

    def show_metrics(self):
        """Numbers of the last run and the diagram's parameters, in the panel."""
        rep = self.rep
        dim, hi, acc = C["dim"], C["fg_hi"], TRACE[0]
        css = (f"<style>td {{ padding: 1px 10px 1px 0; }} th {{ color: {dim}; font-weight: normal; text-align: left;"
               f" padding: 1px 10px 1px 0; }} h4 {{ color: {acc}; margin: 8px 0 3px 0; }}"
               f" .n {{ font-family: '{self.mono}'; color: {hi}; }} .d {{ color: {dim}; }}</style>")
        if rep is None:
            self.metrics.setHtml(css + f"<p class='d'>Run (F5). The phase noise opens in its own window, "
                                       f"and its numbers and the diagram's parameters show here.</p>")
            return

        def row(*cells, head=False):
            tag = "th" if head else "td"
            return "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"

        def n(v):
            return f"<span class='n'>{v}</span>"

        jit, f0_ghz = rep["jit"], f"{rep['f0'] / 1e9:.7f}"
        left = ["<h4>PHASE NOISE</h4><table>",
                row("Oscillator", f"{n(rep['bid'])} at {n(f0_ghz)} GHz"),
                row("RMS jitter", f"{n(f'{jit * 1e15:.1f}')} fs ({fmt_hz(rep['fmin'])} to {fmt_hz(rep['fmax'])})"),
                row("Resolution", f"{n(fmt_hz(rep['res']))} (fs/nperseg); FFT bins {fmt_hz(rep['bin'])}; "
                                  f"Hann noise bandwidth {fmt_hz(1.5 * rep['res'])}"),
                row("Record", f"{rep['cycles']:,} cycles, last {int(self.diagram['sim'].get('pn_cycles', 0)):,} "
                              f"analysed, seed {rep['seed']}" + (f", run {rep['secs']:.1f} s" if rep['secs'] else "")),
                "</table>"]
        lin = rep["lin"]
        if rep["comps"]:
            left += ["<h4>NOISE COMPONENTS</h4><table>",
                     row("Source", "Jitter", "Share of power", "Linear model" if lin else "", head=True)]
            for c in rep["comps"]:
                lj = lin["jit"].get(linear_source(c["label"], rep["diagram"]), None) if lin else None
                minus = rep["net"] and c["label"] != DETERMINISTIC
                left.append(row(comp_name(c) + (" (minus deterministic noise)" if minus else ""),
                                n(f"{c['jit'] * 1e15:.1f} fs"), n(f"{100 * c['jit'] ** 2 / jit ** 2:.1f} %"),
                                n(f"{lj * 1e15:.1f} fs") if lj is not None else ""))
            left.append(row("root sum of squares", n(f"{rep['rss'] * 1e15:.1f} fs"), n(f"{100 * rep['ratio']:.0f} %"),
                            n(f"{lin['jit_total'] * 1e15:.1f} fs") if lin else ""))
            left.append("</table>")
            if rep["bang"] or abs(rep["ratio"] - 1) > 0.15:
                left.append(f"<p class='d'>They do not add up: the loop is nonlinear"
                            f"{' (bang-bang: the gain depends on the jitter, and with every random source off the loop limit-cycles)' if rep['bang'] else ''}.</p>")
            elif rep["net"]:
                left.append("<p class='d'>Each source is its own run minus the deterministic noise, the run with every random "
                            "source off (the loop is treated as linear).</p>")
        else:
            left.append("<h4>NOISE COMPONENTS</h4><p class='d'>Not run (the run was stopped).</p>")
        left.append("<h4>LINEAR MODEL</h4>")
        if lin:
            pm, lj = f"{lin['pm']:.1f} deg", f"{lin['jit_total'] * 1e15:.1f} fs"
            left.append("<table>" + row("Crossover fc", n(fmt_hz(lin["fc"]))) + row("Phase margin", n(pm))
                        + row("Jitter, noise only", n(lj)) + "</table>")
        else:
            left.append("<p class='d'>Not available for this diagram (it covers lf_vco + sspd/spd + gm, "
                        "and spd + loop_filter + vco).</p>")
        left.append("<h4>SPURS</h4>")
        if rep["spurs"]:
            left.append("<table>" + row("#", "Offset", "Integrated", "Peak", head=True)
                        + "".join(row(str(i), n(fmt_hz(fs)), n(f"{p:.1f} dBc"), n(f"{pk:.1f} dBc/Hz"))
                                  for i, (fs, p, pk) in enumerate(rep["spurs"], 1)) + "</table>")
        else:
            left.append("<p class='d'>None 10 dB over the local floor.</p>")
        if getattr(self, "saved", None):
            left.append(f"<p class='d'>Figure: {self.saved}</p>")

        right = ["<h4>SIMULATION</h4><table>"]
        right += [row(label, n(fmt_eng(self.diagram['sim'].get(k, '')))) for k, label in SIM_FIELDS]
        right.append("</table><h4>BLOCKS</h4><table>")
        for b in self.diagram["blocks"]:
            typ = self.lib.get(b["type"])
            p = block_params(typ, b.get("params")) if typ else b.get("params", {})
            vals = ", ".join(f"{k} = {n(fmt_eng(v))}" for k, v in p.items()) or "<span class='d'>no parameters</span>"
            right.append(row(f"<b>{b['id']}</b> <span class='d'>{b['type']}</span>", vals))
        right.append("</table>")
        self.metrics.setHtml(css + "<table width='100%'><tr><td valign='top' width='55%'>" + "".join(left)
                             + "</td><td valign='top'>" + "".join(right) + "</td></tr></table>")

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
        self.log_lines.append((time.strftime("%H:%M:%S"), text, error))
        self._log_line(*self.log_lines[-1])

    def _log_line(self, stamp, text, error):
        col = C["error"] if error else C["fg"]
        safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.logview.appendHtml(f'<pre style="color:{col}; margin:0">[{stamp}] {safe}</pre>')

    # ================================================================ theme
    def switch_theme(self, name):
        """Dark or white, now and at the next start."""
        name = set_theme(name)
        QtCore.QSettings("PLLSim", "PLLSim").setValue("theme", name)
        self.theme_acts[name].setChecked(True)
        apply_style(QtWidgets.QApplication.instance(), self.mono)
        self.btn_explorer.setIcon(activity_icon("blocks"))
        self.btn_run.setIcon(activity_icon("run"))
        self.ptabs.setStyleSheet(f"QTabWidget#panel::pane {{ background: {C['sidebar']}; }}")
        self.metrics.setStyleSheet(f"QTextBrowser#metrics {{ background: {C['sidebar']}; color: {C['fg']}; "
                                   f"border: none; }}")
        for p in (self.sigplot, self.specplot):
            p.setBackground(C["sidebar"])
            for ax in ("bottom", "left", "top", "right"):
                p.getAxis(ax).setPen(C["dim"])
                p.getAxis(ax).setTextPen(C["dim"])
            p.showGrid(x=True, y=True, alpha=0.12)
            p.plotItem.legend.setBrush(QtGui.QColor(C["legend"]))
            p.plotItem.legend.setLabelTextColor(C["fg"])
        for hint in (self.sig_hint, self.spec_hint):
            hint.setColor(C["dim"])
        self.fill_library()
        self.canvas.retheme()
        for i in range(1, self.tabs.count()):
            self.tabs.widget(i).retheme()
        self.logview.clear()
        for line in self.log_lines:
            self._log_line(*line)
        self.plot_signals()
        self.show_metrics()
        self.status(f"{name.capitalize()} theme.")

    def status(self, text, state=None):
        self.status_msg.setText(text)
        restyle(self.statusBar(), "state", state or "")

    def closeEvent(self, e):
        if self.worker:
            self.worker.abort = True
            self.worker.wait(3000)
        if self.pnwin is not None:                  # an independent window: close it with the app
            self.pnwin.close()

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


def apply_style(app, mono):
    """Palette, style sheet and plot defaults of the current theme."""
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


def main(argv):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    ui = first_font(["Segoe UI", "Ubuntu", "Noto Sans", "Cantarell", "DejaVu Sans"], app.font().family())
    mono = first_font(["Cascadia Code", "JetBrains Mono", "Consolas", "DejaVu Sans Mono",
                       "Noto Sans Mono", "Liberation Mono"], "Monospace")
    font = QtGui.QFont(ui)
    font.setPixelSize(13)
    app.setFont(font)
    set_theme(str(QtCore.QSettings("PLLSim", "PLLSim").value("theme", "dark")))   # View > Theme
    apply_style(app, mono)
    path = argv[0] if argv else None             # empty window unless a diagram is given
    w = Main(path, mono)
    w.show()
    sys.exit((getattr(app, "exec", None) or app.exec_)())


if __name__ == "__main__":
    main(sys.argv[1:])
