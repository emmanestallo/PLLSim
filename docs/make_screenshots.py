"""Regenerate the README screenshots: run an example in the GUI offscreen, turn on PHASE NOISE ->
Linear model, and save the window.

    QT_QPA_PLATFORM=offscreen python3 docs/make_screenshots.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "gui"))
sys.path.insert(0, str(ROOT))
import main as M  # noqa: E402
import pyqtgraph as pg  # noqa: E402
from pyqtgraph.Qt import QtWidgets  # noqa: E402

SHOTS = [("sspll", "sspll_linear.png"), ("rspll", "rspll_linear.png"), ("rspll_frac", "rspll_frac_linear.png")]


def main():
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(M.QSS.format(mono="Menlo", **M.C))
    pg.setConfigOptions(antialias=True, background=M.C["sidebar"], foreground=M.C["dim"])
    out = ROOT / "docs" / "screenshots"
    out.mkdir(parents=True, exist_ok=True)
    for ex, fname in SHOTS:
        w = M.Main(M.EXAMPLES / f"{ex}.json", "Menlo")
        w.resize(1500, 1000)
        w.show()
        w.split.setSizes([250, 1250])
        w.vsplit.setSizes([330, 640])                # more room for the phase-noise plot
        app.processEvents()
        w.canvas.fit()
        job = M.sim_job(w.diagram, w.lib)
        t0 = time.time()
        payload = job(lambda f: None, lambda: False)
        w.sim_done(payload, time.time() - t0)
        w.ptabs.setCurrentWidget(w.pnbox)
        w.linear_btn.setChecked(True)
        for _ in range(5):
            app.processEvents()
        w.grab().save(str(out / fname))
        print(out / fname, [it[1].text for it in w.pnplot.plotItem.legend.items])


if __name__ == "__main__":
    main()
