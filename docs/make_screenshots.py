"""Regenerate the README screenshots: run an example in the GUI offscreen (the run and every noise
contribution, as F5 does), and save the main window (METRICS tab) and the phase-noise window.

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

SHOTS = ["sspll", "rspll", "rspll_frac"]


def main():
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(M.QSS.format(mono="DejaVu Sans Mono", **M.C))
    pg.setConfigOptions(antialias=True, background=M.C["sidebar"], foreground=M.C["dim"])
    out = ROOT / "docs" / "screenshots"
    out.mkdir(parents=True, exist_ok=True)
    for ex in SHOTS:
        w = M.Main(M.EXAMPLES / f"{ex}.json", "DejaVu Sans Mono")
        w.resize(1500, 950)
        w.show()
        w.split.setSizes([250, 1250])
        w.vsplit.setSizes([380, 570])
        app.processEvents()
        w.canvas.fit()
        t0 = time.time()
        payload = M.sim_job(w.diagram, w.lib, name=ex)(lambda f: None, lambda: False)
        w.sim_done(payload, time.time() - t0)
        for _ in range(10):
            app.processEvents()
        w.grab().save(str(out / f"{ex}_gui.png"))
        w.pnwin.grab().save(str(out / f"{ex}_figure.png"))
        print(out / f"{ex}_gui.png", out / f"{ex}_figure.png", f"{payload[2]['jit'] * 1e15:.1f} fs")
        w.dirty = False
        w.close()


if __name__ == "__main__":
    main()
