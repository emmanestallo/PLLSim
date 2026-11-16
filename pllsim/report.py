"""Phase-noise report of a run: the total, its noise components and the linear model in one figure.

    from pllsim import load_library, load_diagram, run
    from pllsim.report import save_report
    r = run(d, lib)
    info = save_report(r, d, lib, "runs/my_pll_pn.png")

The figure (styled after docs/fractional_spurs.png) shows
- total: L(f) of the oscillator edges from the run itself, every FFT bin, so spurs keep their height;
- components: one re-run per noise source with the others off (each block's `noise` entries), plus one
  run with no random noise at all (delta-sigma, DTC and DLF quantization, limit cycles). They are
  smoothed in log-spaced bins. They add up to the total only in a linear loop: a bang-bang loop's gain
  depends on the jitter, and its no-noise run limit-cycles. The side panel compares their sum of
  squares with the total;
- linear model (pllsim.linear), dashed, per source and total, when the diagram is a sampling PLL that
  from_diagram knows, with its crossover fc dotted;
- spurs: lines at least 10 dB over the local floor, listed by integrated power (sum of L df over the
  Hann main lobe, minus the floor), which does not depend on the resolution, at the frequency of the
  peak FFT bin (within one bin of the true line).

The component runs go to worker processes (spawn), so they cost about one run's time plus a few
seconds of process start-up (spd_pll: a 0.8 s run, a 4 s report; rspll_frac: 6.5 s and 10 s). A script
that calls save_report with parallel=True needs the usual `if __name__ == "__main__":` guard.
"""
import math
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

from .analysis import phase_noise, welch_segment
from .engine import load_block_file, noise_sources, only_noise, run

DETERMINISTIC = "no random noise (DSM, quantization, limit cycles)"
COLORS = {"reference": "#ff7f0e", "oscillator": "#2ca02c", "sampler": "#9467bd", "phase detector": "#8c564b",
          "deterministic": "#7f7f7f", "other": "#e377c2"}
CATEGORY = {"reference": "reference", "ref_step": "reference", "ref_pm": "reference",
            "vco": "oscillator", "dco": "oscillator", "lf_vco": "oscillator",
            "spd": "sampler", "sspd": "sampler", "ramp_spd": "sampler", "bbpd": "phase detector"}
LINEAR_CATEGORY = {"reference": "reference", "vco": "oscillator", "sampler": "sampler"}


# ---------------------------------------------------------------------- shared with the GUI
def pn_curves(r, s):
    """Oscillator phase noise of a run: {block id: (f, L, jitter, f0)}, every FFT bin."""
    out = {}
    for bid, e in r.edges.items():
        if len(e) > 2000:
            out[bid] = phase_noise(e, float(s.get("fmin", 10e3)), float(s.get("fmax", 100e6)))
    return out


def smooth(f, L, n=400):
    """Power-average L(f) in n log-spaced bins (easier to read; flattens spurs)."""
    if len(f) < n:
        return f, L
    edges = np.geomspace(f[0], f[-1] * 1.0001, n + 1)
    idx = np.digitize(f, edges) - 1
    cnt = np.bincount(idx, minlength=n)
    keep = cnt > 0
    fb = np.bincount(idx, f, n)[keep] / cnt[keep]
    pb = np.bincount(idx, 10 ** (L / 10), n)[keep] / cnt[keep]
    return fb, 10 * np.log10(pb)


def contribution_runs(d, lib):
    """[(keep, label)]: one run per noise source that is on, then one with no random noise.

    keep is (block id, param) for a single-source run and () for the no-noise run (only_noise turns
    every source off).
    """
    runs = [((bid, k), f"{bid}.{k} only") for bid, k, _ in noise_sources(d, lib)]
    return runs + [((), DETERMINISTIC)]


# ---------------------------------------------------------------------- components
def _component(d, lib, keep, label, bid):
    r = run(only_noise(d, lib, keep or None), lib)
    curves = pn_curves(r, d["sim"])
    if not curves:
        return label, None, None, float("nan")
    f, L, jit, _ = curves.get(bid) or next(iter(curves.values()))
    return label, f, L, jit


def _component_job(args):
    """Worker process: rebuild the library from the block files, run one component."""
    d, paths, keep, label, bid = args
    lib = {name: load_block_file(p) for name, p in paths.items()}
    return _component(d, lib, keep, label, bid)


def components(d, lib, bid=None, parallel=True, stop=None, progress=None):
    """[(label, f, L, jitter)] for contribution_runs(d, lib), in that order; None if stopped.

    parallel: run them at once in worker processes (falls back to one after another if the pool
    cannot start). stop() returning True abandons them; progress(fraction) reports completed runs.
    """
    runs = contribution_runs(d, lib)
    if parallel and len(runs) > 1:
        paths = {b["type"]: str(lib[b["type"]].path) for b in d["blocks"]}
        jobs = [(d, paths, keep, label, bid) for keep, label in runs]
        try:
            ex = ProcessPoolExecutor(max_workers=min(len(jobs), os.cpu_count() or 2),
                                     mp_context=mp.get_context("spawn"))
        except (OSError, ValueError, NotImplementedError):
            ex = None
        if ex is not None:
            try:
                futs = [ex.submit(_component_job, j) for j in jobs]
                while True:
                    done, pending = wait(futs, timeout=0.25)
                    if progress:
                        progress(len(done) / len(futs))
                    if not pending:
                        return [fu.result() for fu in futs]     # a SimError in a run is raised here
                    if stop and stop():
                        for p in list((getattr(ex, "_processes", None) or {}).values()):
                            p.terminate()
                        return None
            except (BrokenProcessPool, OSError):    # the pool died (not a simulation error): run them here
                pass
            finally:
                ex.shutdown(wait=True, cancel_futures=True)
    out = []
    for i, (keep, label) in enumerate(runs):
        if stop and stop():
            return None
        out.append(_component(d, lib, keep, label, bid))
        if progress:
            progress((i + 1) / len(runs))
    return out


def category(label, d):
    """Colour group of a component label ("ref.pn_dbc only", or the no-noise run)."""
    if label == DETERMINISTIC:
        return "deterministic"
    bid = label.split(".", 1)[0]
    typ = next((b["type"] for b in d["blocks"] if b["id"] == bid), "")
    return CATEGORY.get(typ, "other")


# ---------------------------------------------------------------------- linear model and spurs
def linear_overlay(d, lib, fmin, fmax, n=2000):
    """{"f", "parts": {source: L}, "total", "fc", "pm"} from pllsim.linear, or None if it does not apply."""
    try:
        from .linear import from_diagram
        m = from_diagram(d, lib)
        f = np.geomspace(fmin, fmax, n)
        parts = m.contributions(f, "sd")
        if not parts:
            return None
        fc, pm = m.metrics()
        tot = sum(parts.values())
        return {"f": f, "parts": parts, "total": tot, "fc": fc, "pm": pm,
                "jit": {k: m.jitter(v, f) for k, v in parts.items()}, "jit_total": m.jitter(tot, f)}
    except Exception:
        return None


def find_spurs(f, L, res, thresh=10.0, nmax=6):
    """[(f, dBc integrated, peak dBc/Hz)] of lines at least thresh dB over the local floor.

    res = fs / nperseg. The Hann main lobe is +-2 res; the power is summed over it (and a bin) and the
    local floor (a running median) is taken off.
    """
    from scipy.ndimage import median_filter
    if len(f) < 50:
        return []
    df = f[1] - f[0]
    half = int(math.ceil(2 * res / df)) + 1
    w = max(15 * half, 41) | 1
    floor = median_filter(L, size=w, mode="nearest")
    P, Pf = 10 ** (L / 10), 10 ** (floor / 10)
    cand = np.nonzero(L - floor >= thresh)[0]
    cand = cand[(cand >= 2 * half) & (cand < len(f) - half)]
    found = []
    for i in cand[np.argsort(-L[cand])]:
        if any(abs(i - j) <= 2 * half for j, _, _ in found):
            continue
        j = i - half + int(np.argmax(L[i - half:i + half + 1]))
        lobe = P[j - half:j + half + 1].sum() * df
        base = Pf[j] * df * (2 * half + 1)
        if lobe > base:
            found.append((j, 10 * math.log10(lobe - base), L[j]))
    found.sort(key=lambda t: -t[1])
    return sorted([(f[j], p, pk) for j, p, pk in found[:nmax]])


# ---------------------------------------------------------------------- the figure
def _hz(v):
    for unit, s in ((1e9, "GHz"), (1e6, "MHz"), (1e3, "kHz")):
        if abs(v) >= unit:
            return f"{v / unit:.4g} {s}"
    return f"{v:.4g} Hz"


def net_components(parts, d, nbins=300):
    """Components ready to draw: [{label, cat, f, L, jit, raw_jit}], and whether they are net.

    Every single-source run still carries the deterministic part (the no-noise run: DSM, DTC and DLF
    quantization). In a linear loop that part is taken off each source, in power, after smoothing
    both in the same log bins, and the jitter becomes sqrt(sigma^2 - sigma_det^2): then the components
    add up to the total. A bang-bang loop is not linear, so its runs are shown as they are.
    """
    if not parts:
        return [], False
    linear_loop = not any(b["type"] == "bbpd" for b in d["blocks"])
    det = next((p for p in parts if p[0] == DETERMINISTIC and p[1] is not None), None)
    net = linear_loop and det is not None and np.isfinite(det[3]) and det[3] * 1e15 >= 1e-3
    dsm = smooth(det[1], det[2], nbins) if net else None
    out = []
    for label, cf, cL, cj in parts:
        if cf is None or not np.isfinite(cj):
            continue
        sf, sL = smooth(cf, cL, nbins)
        jit = cj
        if net and label != DETERMINISTIC:
            if len(cf) == len(det[1]) and len(sf) == len(dsm[0]):
                p = 10 ** (sL / 10) - 10 ** (dsm[1] / 10)
                sL = np.where(p > 0, 10 * np.log10(np.maximum(p, 1e-300)), np.nan)
            jit = math.sqrt(max(cj ** 2 - det[3] ** 2, 0.0))
        out.append(dict(label=label, cat=category(label, d), f=sf, L=sL, jit=jit, raw_jit=cj))
    return out, net


def figure(total, parts, lin, spurs, meta):
    """Build the matplotlib Figure (no pyplot, so it is safe inside the Qt app)."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    f, L, jit = total
    fig = Figure(figsize=(12, 5.4), dpi=130)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.065, 0.115, 0.655, 0.79])
    ax.semilogx(f, L, color="#1f77b4", lw=0.6, zorder=3, label=f"total (timestamp model): {jit * 1e15:.1f} fs")
    comps, net = net_components(parts, meta["diagram"])
    for c in comps:
        if c["jit"] * 1e15 < 1e-3:
            continue
        name = "no random noise" if c["label"] == DETERMINISTIC else c["label"].replace(" only", "")
        tag = " (minus no-noise run)" if net and c["label"] != DETERMINISTIC else ""
        ax.semilogx(c["f"], c["L"], color=COLORS[c["cat"]], lw=1.4, alpha=0.95, zorder=4,
                    label=f"{name}{tag}: {c['jit'] * 1e15:.1f} fs")
    if lin:
        for src, S in lin["parts"].items():
            cat = LINEAR_CATEGORY.get(src, "other")
            ax.semilogx(lin["f"], 10 * np.log10(S), color=COLORS[cat], lw=1.0, ls="--", zorder=5,
                        label=f"linear {src}: {lin['jit'][src] * 1e15:.1f} fs")
        ax.semilogx(lin["f"], 10 * np.log10(lin["total"]), color="k", lw=1.1, ls="--", zorder=5,
                    label=f"linear total (noise only): {lin['jit_total'] * 1e15:.1f} fs")
        ax.axvline(lin["fc"], color="0.55", lw=0.8, ls=":", zorder=1)
    top = max(float(np.max(L)), *(p for _, _, p in spurs)) if spurs else float(np.max(L))
    lo = float(np.percentile(L, 0.5))
    ax.set_ylim(max(lo - 12, top - 140), top + 12)
    for n, (fs_, p, pk) in enumerate(spurs, 1):
        ax.plot([fs_], [pk + 3], marker="v", color="k", ms=4, zorder=6)
        ax.annotate(str(n), (fs_, pk + 4.5), ha="center", fontsize=7)
    ax.set_xlim(f[0], f[-1])
    ax.grid(True, which="both", alpha=0.3)
    ax.set_ylabel("L(f) (dBc/Hz)")
    ax.set_xlabel(f"offset frequency (Hz), resolution {_hz(meta['res'])} (fs/nperseg)"
                  + ("; components smoothed in log bins" if comps else ""))
    ax.set_title(f"{meta['name']}: {meta['bid']} at {meta['f0'] / 1e9:.6f} GHz, {jit * 1e15:.1f} fs rms "
                 f"({_hz(meta['fmin'])} to {_hz(meta['fmax'])})", fontsize=10)
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, fontsize=7, loc="lower left", bbox_to_anchor=(0.728, 0.105), framealpha=0.95,
               title="jitter over the band", title_fontsize=7)

    rows = [f"total          {jit * 1e15:8.1f} fs", f"  {_hz(meta['fmin'])} to {_hz(meta['fmax'])}"]
    if comps:
        ss = sum(c["jit"] ** 2 for c in comps)
        ratio = ss / jit ** 2 if jit > 0 else float("nan")
        bang = any(b["type"] == "bbpd" for b in meta["diagram"]["blocks"])
        det_on = any(c["label"] == DETERMINISTIC and c["jit"] * 1e15 >= 1e-3 for c in comps)
        rows += ["", "components: one run per source,", "  the others off" + (", minus the" if net else "")]
        if net:
            rows.append("  no-noise run (treated as linear)")
        elif det_on:
            rows.append("  (each includes the no-noise part)")
        rows += [f"  root sum sq. {math.sqrt(ss) * 1e15:8.1f} fs", f"  = {ratio * 100:.0f} % of the total power"]
        if bang or abs(ratio - 1) > 0.15:
            rows += ["  they do not add here: the", "  loop is nonlinear" + (" (bang-bang)" if bang else "")]
    if lin:
        rows += ["", f"linear model: fc {_hz(lin['fc'])} (dotted)", f"  phase margin {lin['pm']:.0f} deg"]
    rows += ["", "spurs (integrated power)"]
    rows += [f"  {n}: {_hz(fs_):>11s} {p:7.1f} dBc" for n, (fs_, p, pk) in enumerate(spurs, 1)] or ["  none 10 dB over the floor"]
    rows += ["", f"{meta['cycles']:,} cycles, seed {meta['seed']}" + (f", {meta['secs']:.1f} s" if meta.get("secs") else "")]
    fig.text(0.733, 0.905, "\n".join(rows), va="top", ha="left", fontsize=7.4, family="monospace",
             bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    return fig


def save_report(r, d, lib, path, contrib=True, linear=True, parallel=True, parts=None, name=None,
                stop=None, progress=None, secs=None):
    """Compute the components (unless given as parts), draw the figure and save it to path.

    Returns a summary dict (path, block, f0, jitter, components, spurs, linear fc), None if the run has
    no oscillator edges to analyse or stop() asked to abandon it.
    """
    s = d.get("sim", {})
    fmin, fmax = float(s.get("fmin", 10e3)), float(s.get("fmax", 100e6))
    curves = pn_curves(r, s)
    if not curves:
        return None
    bid, (f, L, jit, f0) = next(iter(curves.items()))
    seg, _ = welch_segment(len(r.edges[bid]))
    res = f0 / seg
    if parts is None and contrib:
        parts = components(d, lib, bid, parallel=parallel, stop=stop, progress=progress)
        if parts is None:
            return None
    lin = linear_overlay(d, lib, fmin, fmax) if linear else None
    spurs = find_spurs(f, L, res)
    meta = dict(name=name or "diagram", bid=bid, f0=f0, res=res, fmin=fmin, fmax=fmax, diagram=d,
                cycles=int(r.sim.n), seed=int(s.get("seed", 1)), secs=secs)
    fig = figure((f, L, jit), parts, lin, spurs, meta)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    comps, net = net_components(parts, d)
    return {"path": path, "bid": bid, "f0": f0, "jitter": jit, "res": res, "spurs": spurs,
            "components": [(c["label"], c["jit"]) for c in comps], "net": net,
            "fc": lin["fc"] if lin else None}


def default_path(diagram_path):
    """runs/<diagram name>_pn.png next to the diagram file."""
    p = Path(diagram_path)
    return p.parent / "runs" / f"{p.stem}_pn.png"
