"""Phase-noise report of a run: the total, its noise components, the deterministic noise and the linear model in
one figure.

    from pllsim import load_library, load_diagram, run
    from pllsim.report import save_report
    r = run(d, lib)
    info = save_report(r, d, lib, "runs/my_pll_pn.png")

The figure (styled after docs/fractional_spurs.png; analyze() computes it, draw() draws it into any
matplotlib Figure, so the GUI's plot window shows the same thing, and draw_axes() into one Axes of a
larger figure) shows
- total: L(f) of the oscillator edges from the run itself, every FFT bin, so spurs keep their height;
- components: one re-run per noise source with the others off (each block's `noise` entries), plus the
  deterministic noise: the run with every random noise source off (the "no-noise run": delta-sigma, DTC
  and DLF quantization, a DTC's dither sequence, which is the same in every run, limit cycles), smoothed in
  log-spaced bins. Each single-source run also carries the deterministic part, so unless the loop has a
  BBPD it is treated as linear and the deterministic noise is subtracted from each source. A bang-bang loop's
  components do not add (its gain depends on the jitter, and its no-noise run limit-cycles); the spur
  box compares their sum of squares with the total;
- linear model (pllsim.linear), dashed, per source (in the source's colour) and total (black), when the
  diagram is a sampling PLL that from_diagram knows, with its crossover fc dotted;
- spurs: lines at least 10 dB over the local floor, listed by integrated power (sum of L df over the
  Hann main lobe, minus the floor), which does not depend on the resolution, at the frequency of the
  peak FFT bin (within one bin of the true line).
The legend gives the rms jitter of the total, of each component and of the deterministic noise, all from the
timestamp model. The linear model is not in the legend: the x-axis label says what the dashed curves are, and
its jitter is in the GUI's METRICS tab and in analyze()["lin"].

Stored curves (no run at hand) are drawn in the same look with report_from_curves():

    rep = report_from_curves("my_pll", "vco1", f0, f, L, jit, res, comps=[("ref.pn_dbc only", "reference", fr, Lr, jr)])
    save_figure(rep, "my_pll_pn.png", dpi=200)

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

# Internal label of the run with every random noise source off. It is a key in stored results (results.json, .npz
# files of other repositories), so its text stays; what is displayed is DETERMINISTIC_NAME (comp_name, label_name).
DETERMINISTIC = "no random noise (DSM, quantization, limit cycles)"
DETERMINISTIC_NAME = "deterministic noise"
NBINS = 300                       # log-spaced bins of a smoothed component curve
COLORS = {"reference": "#ff7f0e", "oscillator": "#2ca02c", "sampler": "#9467bd", "phase detector": "#8c564b",
          "ramp resistor": "#d99a00", "ramp reset": "#a0522d", "ramp current source": "#bc5090",
          "vdac": "#003f5c", "dtc": "#17a589", "t0 jitter": "#5a6577", "deterministic": "#7f7f7f",
          "other": "#e377c2"}
CATEGORY = {"reference": "reference", "ref_step": "reference", "ref_pm": "reference",
            "vco": "oscillator", "dco": "oscillator", "lf_vco": "oscillator",
            "spd": "sampler", "sspd": "sampler", "slope_spd": "sampler", "ramp_spd": "sampler", "fold_spd": "sampler",
            "bbpd": "phase detector", "dtc": "dtc"}
LINEAR_CATEGORY = {"reference": "reference", "vco": "oscillator", "sampler": "sampler", "ramp resistor": "ramp resistor",
                   "ramp reset": "ramp reset", "ramp current source": "ramp current source", "vdac": "vdac", "dtc": "dtc",
                   "t0 jitter": "t0 jitter",
                   "dtc quantization": "deterministic"}   # dithered DTC quantization: it sits in the no-noise run
LINEAR_SOURCE = {"reference": "reference", "oscillator": "vco", "sampler": "sampler",
                 "dtc": "dtc"}                                                          # category -> linear source
LINEAR_PARAM = {("slope_spd", "res"): "ramp resistor", ("slope_spd", "rst"): "ramp reset",
                ("slope_spd", "isrc"): "ramp current source", ("vdac", "vn"): "vdac",
                ("fold_spd", "res"): "ramp resistor", ("fold_spd", "rst"): "ramp reset",
                ("fold_spd", "isrc"): "ramp current source", ("fold_spd", "jt0"): "t0 jitter"}
                # (block type, noise param) -> linear source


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
def _component(d, lib, keep, label, bid, edges=False):
    r = run(only_noise(d, lib, keep or None), lib)
    curves = pn_curves(r, d["sim"])
    if not curves:
        return label, None, None, float("nan"), None
    key = bid if bid in curves else next(iter(curves))
    f, L, jit, _ = curves[key]
    return label, f, L, jit, (r.edges[key] if edges else None)


def _component_job(args):
    """Worker process: rebuild the library from the block files, run one component."""
    d, paths, keep, label, bid, edges = args
    lib = {name: load_block_file(p) for name, p in paths.items()}
    return _component(d, lib, keep, label, bid, edges)


def components(d, lib, bid=None, parallel=True, stop=None, progress=None, edges=False):
    """[(label, f, L, jitter, edge times or None)] for contribution_runs(d, lib), in that order; None if
    stopped. edges: also return each run's oscillator edge times (for the edge-by-edge subtraction).

    parallel: run them at once in worker processes (falls back to one after another if the pool
    cannot start). stop() returning True abandons them; progress(fraction) reports completed runs.
    """
    runs = contribution_runs(d, lib)
    if parallel and len(runs) > 1:
        paths = {b["type"]: str(lib[b["type"]].path) for b in d["blocks"]}
        jobs = [(d, paths, keep, label, bid, edges) for keep, label in runs]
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
        out.append(_component(d, lib, keep, label, bid, edges))
        if progress:
            progress((i + 1) / len(runs))
    return out


def category(label, d):
    """Colour group of a component label ("ref.pn_dbc only", or the no-noise run)."""
    if label == DETERMINISTIC:
        return "deterministic"
    bid, _, rest = label.partition(".")
    typ = next((b["type"] for b in d["blocks"] if b["id"] == bid), "")
    return LINEAR_PARAM.get((typ, rest.split()[0] if rest else "")) or CATEGORY.get(typ, "other")


def linear_source(label, d):
    """Key in the linear model's per-source dict that a component run ("block.param only") corresponds to,
    or "" if the model has none (the no-noise run, a bang-bang PD)."""
    if label == DETERMINISTIC:
        return ""
    bid, _, rest = label.partition(".")
    typ = next((b["type"] for b in d["blocks"] if b["id"] == bid), "")
    return LINEAR_PARAM.get((typ, rest.split()[0] if rest else "")) or LINEAR_SOURCE.get(category(label, d), "")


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

    Lines are taken strongest first, and a line's summing window never overlaps that of a stronger one:
    both the candidate bin and the peak it is moved to must lie more than two windows' half-widths from
    every line already found. (Checking only the candidate let the peak search walk back onto the skirt
    of a strong line, so one tone on a low floor came out as two entries: the second carried the share
    of the first line's power in the bins the two windows had in common, e.g. -69 dBc next to a -66 dBc
    line, 42 kHz away.)

    Limits that follow from these rules. df is the bin spacing (fs / nfft; with the report's zero padding
    res / 2 < df <= res) and half = ceil(2 res / df) + 1 bins (3 when nfft = nperseg, up to 5 with padding),
    so 2 half df is 5 to 8 res. res = fs / nperseg is about 4.5 / (record length) (welch_segment).
      Lowest frequency: candidate bins start 2 half bins above the first bin of the band, at f[0] + 2 half df
          (about fmin + 5 to 8 res). A line whose peak lies lower is found only through a bin of its main
          lobe (+-2 res) at or above that point that is itself thresh over the floor, so a strong line
          reaches down to about 2 res below that point, never below f[0] + half df. The top of the band
          loses half bins.
      Spacing: a weaker line whose candidate bin or peak lies within 2 half bins (5 to 8 res) of a stronger
          line already found is dropped, and its power inside the stronger line's window (+-half bins) is
          added to the stronger line's level. Beyond that the weaker line's peak search (+-half bins around
          its candidate) can still end on the stronger line's skirt, where the window's leakage is higher
          than the weaker line's own peak: the line is then reported up to half bins too close to the
          stronger one, with a level that includes the skirt (too high). With the Hann window this needs
          a large level difference (seen at 60 dB, 6 to 8.5 res apart: shifted by up to 2.5 res, +14 dB;
          not seen at 38 dB). Without zero padding a tone centred on a bin has no leakage past +-1 bin.
      Floor and threshold: a bin is a candidate when it is thresh dB over the running median of
          w = max(15 half, 41) bins (about 7.5 half bins, 18 to 30 res, to either side). A tone of
          integrated power P has a Hann peak density of P / (1.5 res), so the smallest line reported is about
          floor + thresh + 10 log10(1.5 res) (dBc, floor in dBc/Hz), up to 1.4 dB more for a tone between
          two bins when nfft = nperseg: it falls with the floor and with a longer record (a record four times
          longer lowers it by 6 dB). The median rises near a line strong enough for its skirt to fill a
          large part of the window, so a weak line close to a very strong one can drop out (seen: -80 dBc
          at 6 to 15 res from a -10 dBc line, floor -130 dBc/Hz).
      Only the nmax strongest lines are returned.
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
        if any(abs(j - k) <= 2 * half for k, _, _ in found):
            continue                                       # the peak is on a stronger line's skirt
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


def net_components(parts, d, nbins=NBINS):
    """Components ready to draw: [{label, cat, f, L, jit, raw_jit}], and whether they are net.

    Every single-source run still carries the deterministic part (the no-noise run: DSM, DTC and DLF
    quantization). Unless the loop has a BBPD it is treated as linear and that part is taken off each
    source. With the runs' edge times (the same deterministic sequence in every run, edge for edge),
    the subtraction is done on the edges, t_source - t_no_noise, before the spectrum: exact, and it
    works even when the deterministic part is far above the source (an uncancelled delta-sigma).
    Without them (or if the edge counts differ) the smoothed spectra are subtracted, which fails where
    the source is well below the deterministic part. A bang-bang loop's runs are shown as they are.
    """
    if not parts:
        return [], False
    s = d.get("sim", {})
    fmin, fmax = float(s.get("fmin", 10e3)), float(s.get("fmax", 100e6))
    linear_loop = not any(b["type"] == "bbpd" for b in d["blocks"])
    det = next((p for p in parts if p[0] == DETERMINISTIC and p[1] is not None), None)
    net = linear_loop and det is not None and np.isfinite(det[3]) and det[3] * 1e15 >= 1e-3
    e_det = det[4] if net and len(det) > 4 else None
    dsm = smooth(det[1], det[2], nbins) if net else None
    out = []
    for part in parts:
        label, cf, cL, cj = part[:4]
        e = part[4] if len(part) > 4 else None
        if cf is None or not np.isfinite(cj):
            continue
        sf, sL = smooth(cf, cL, nbins)
        jit = cj
        if net and label != DETERMINISTIC:
            if e is not None and e_det is not None and len(e) == len(e_det):
                n = len(e)
                T = (e_det[-1] - e_det[0]) / (n - 1)
                t = e_det[0] + np.arange(n) * T + (e - e_det)      # the source's own edge deviation
                df, dL, jit, _ = phase_noise(t, fmin, fmax)
                sf, sL = smooth(df, dL, nbins)
            else:
                if len(cf) == len(det[1]) and len(sf) == len(dsm[0]):
                    pw = 10 ** (sL / 10) - 10 ** (dsm[1] / 10)
                    sL = np.where(pw > 0, 10 * np.log10(np.maximum(pw, 1e-300)), np.nan)
                jit = math.sqrt(max(cj ** 2 - det[3] ** 2, 0.0))
        out.append(dict(label=label, cat=category(label, d), f=sf, L=sL, jit=jit, raw_jit=cj))
    return out, net


def analyze(r, d, lib, parts=None, contrib=True, linear=True, parallel=True, stop=None, progress=None,
            name=None, secs=None):
    """Everything the figure and the GUI's metrics show, from a finished run, as a dict (None if the run
    has no oscillator edges, or stop() abandoned the component runs).

    parts: the single-source curves if already run; otherwise they are run here when contrib is on.
    """
    s = d.get("sim", {})
    fmin, fmax = float(s.get("fmin", 10e3)), float(s.get("fmax", 100e6))
    curves = pn_curves(r, s)
    if not curves:
        return None
    bid, (f, L, jit, f0) = next(iter(curves.items()))
    seg, nfft = welch_segment(len(r.edges[bid]))
    linear_loop = not any(b["type"] == "bbpd" for b in d["blocks"])
    if parts is None and contrib:
        parts = components(d, lib, bid, parallel=parallel, stop=stop, progress=progress, edges=linear_loop)
        if parts is None:
            return None
    comps, net = net_components(parts, d)
    parts = [p[:4] for p in parts] if parts else parts             # the edge times are not kept
    ss = sum(c["jit"] ** 2 for c in comps)
    lin = linear_overlay(d, lib, fmin, fmax) if linear else None
    return dict(name=name or "diagram", bid=bid, f0=f0, f=f, L=L, jit=jit, fmin=fmin, fmax=fmax,
                res=f0 / seg, bin=f0 / nfft, seg=seg, nfft=nfft, parts=parts, comps=comps, net=net,
                rss=math.sqrt(ss), ratio=ss / jit ** 2 if jit > 0 else float("nan"),
                bang=any(b["type"] == "bbpd" for b in d["blocks"]), lin=lin, spurs=find_spurs(f, L, f0 / seg),
                cycles=int(r.sim.n), seed=int(s.get("seed", 1)), fref=float(r.sim.fref), secs=secs, diagram=d)


def report_from_curves(name, bid, f0, f, L, jit, res, comps=(), net=False, bang=False, lin=None,
                       fmin=None, fmax=None, spurs=None):
    """The dict draw() and draw_axes() need, from stored curves instead of a run.

    name, bid, f0: diagram name, oscillator block id and its frequency (Hz), for the title.
    f, L, jit:  the total: every FFT bin (Hz > 0, ascending; dBc/Hz) and its rms jitter (s).
    res:        resolution fs / nperseg (Hz).
    comps:      [(label, category, f, L, jit)]. label: as contribution_runs gives it ("ref.pn_dbc only", or
                DETERMINISTIC) or any text; category: a key of COLORS (any other one is drawn as "other").
                A curve of more than NBINS points is smoothed here as a run's components are; a shorter one
                is taken as already smoothed and drawn as given. An entry without a curve or with a jitter
                that is not finite is left out, as in a run's report.
    net:        the components are net of the deterministic noise (the legend then says so).
    bang:       the loop is bang-bang (the box then says that the components do not add).
    lin:        None, or the dashed curves: {"f", "parts": {source: power spectral density, linear (not dB)},
                "total", "fc"}, as linear_overlay() gives it. A source named as in LINEAR_CATEGORY takes that
                colour. Optional: "name", what the x-axis label calls the curves (default "linear model"),
                and "jit", "jit_total", "pm", which the figure does not use.
    fmin, fmax: the jitter band in the title (default: the ends of f).
    spurs:      None: find_spurs(f, L, res); else [(f, dBc, peak dBc/Hz)], used as given.
    """
    f, L = np.asarray(f, float), np.asarray(L, float)
    out = []
    for label, cat, cf, cL, cj in comps:
        if cf is None or not np.isfinite(cj):
            continue
        cf, cL = np.asarray(cf, float), np.asarray(cL, float)
        if len(cf) > NBINS:
            cf, cL = smooth(cf, cL, NBINS)
        out.append(dict(label=label, cat=cat if cat in COLORS else "other", f=cf, L=cL, jit=float(cj)))
    ss = sum(c["jit"] ** 2 for c in out)
    return dict(name=name, bid=bid, f0=f0, f=f, L=L, jit=jit, fmin=float(f[0] if fmin is None else fmin),
                fmax=float(f[-1] if fmax is None else fmax), res=res, comps=out, net=net, rss=math.sqrt(ss),
                ratio=ss / jit ** 2 if jit > 0 else float("nan"), bang=bang, lin=lin,
                spurs=find_spurs(f, L, res) if spurs is None else list(spurs))


def label_name(label):
    """A component label as it is printed: the internal DETERMINISTIC reads "deterministic noise (DSM, ...)"."""
    return label.replace("no random noise", DETERMINISTIC_NAME) if label == DETERMINISTIC else label


def comp_name(c):
    """Short name of a component, for the legend and the metrics."""
    return DETERMINISTIC_NAME if c["label"] == DETERMINISTIC else c["label"].replace(" only", "")


OVERLAY_COLORS = ["#17becf", "#bcbd22", "#d62728", "#8c564b"]


def draw(fig, rep, overlays=(), smooth_total=False, show_linear=True, title=None):
    """Draw the report into a matplotlib Figure (Agg for files, QtAgg in the GUI's plot window), which is
    cleared first. The options are those of draw_axes."""
    fig.clear()
    fig.set_facecolor("white")
    return draw_axes(fig.add_axes([0.075, 0.115, 0.905, 0.80]), rep, overlays, smooth_total, show_linear, title)


def draw_axes(ax, rep, overlays=(), smooth_total=False, show_linear=True, title=None):
    """Draw the report on one Axes, e.g. one panel of a larger figure, in the style of
    docs/fractional_spurs.png: one log-frequency axis, legend upper right, spur table top left.

    rep:          from analyze() or report_from_curves().
    overlays:     [(label, f, L)] drawn dash-dotted, e.g. time wires referred to the output.
    smooth_total: average the total in log-spaced bins (flattens spurs).
    show_linear:  draw the linear model (dashed; named in the x-axis label, not in the legend).
    title:        replaces the standard title (None).
    """
    f, L, jit = rep["f"], rep["L"], rep["jit"]
    tf, tL = smooth(f, L, 400) if smooth_total else (f, L)
    ax.semilogx(tf, tL, color="#1f77b4", lw=0.7, zorder=3,
                label=f"timestamp model (total): {jit * 1e15:.1f} fs" + (" (smoothed)" if smooth_total else ""))
    for c in rep["comps"]:
        if c["jit"] * 1e15 < 1e-3:
            continue
        tag = f" minus {DETERMINISTIC_NAME}" if rep["net"] and c["label"] != DETERMINISTIC else ""
        ax.semilogx(c["f"], c["L"], color=COLORS[c["cat"]], lw=1.3, alpha=0.95, zorder=4,
                    label=f"{comp_name(c)}{tag}: {c['jit'] * 1e15:.1f} fs")
    lin = rep["lin"] if show_linear else None
    if lin:
        for src, S in lin["parts"].items():
            ax.semilogx(lin["f"], 10 * np.log10(S), color=COLORS[LINEAR_CATEGORY.get(src, "other")], lw=0.9,
                        ls="--", zorder=5)
        ax.semilogx(lin["f"], 10 * np.log10(lin["total"]), color="k", lw=1.0, ls="--", zorder=5)
        ax.axvline(lin["fc"], color="0.6", lw=0.8, ls=":", zorder=1)
    for i, (label, of, oL) in enumerate(overlays):
        ax.semilogx(of, oL, color=OVERLAY_COLORS[i % len(OVERLAY_COLORS)], lw=0.9, ls="-.", zorder=4, label=label)
    spurs = rep["spurs"]
    top = max([float(np.max(L))] + [pk for _, _, pk in spurs])
    lo = float(np.percentile(L, 0.5))
    ax.set_ylim(max(lo - 12, top - 150), top + 32)
    for n, (fs_, p, pk) in enumerate(spurs, 1):
        ax.plot([fs_], [pk + 2.5], marker="v", color="k", ms=4, zorder=6)
        ax.annotate(str(n), (fs_, pk + 4), ha="center", fontsize=7)
    rows = ["spur (integrated power)        dBc"]
    rows += [f"{n}: {_hz(fs_):>11s}         {p:6.1f}" for n, (fs_, p, _) in enumerate(spurs, 1)] or ["none 10 dB over the floor"]
    if rep["comps"]:
        rows.append(f"components: root sum sq. {rep['rss'] * 1e15:.1f} fs = {rep['ratio'] * 100:.0f} % of total power")
        if rep["net"]:
            rows.append(f"* each source minus the {DETERMINISTIC_NAME}, edge by edge (treated as linear)")
        if rep["bang"] or abs(rep["ratio"] - 1) > 0.15:
            rows.append("* components do not add: the loop is nonlinear" + (" (bang-bang)" if rep["bang"] else ""))
    ax.text(0.012, 0.975, "\n".join(rows), transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
            family="monospace", bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.92), zorder=7)
    ax.set_xlim(f[0], f[-1])
    ax.grid(True, which="both", alpha=0.3)
    ax.set_ylabel("L(f) (dBc/Hz)")
    ax.set_xlabel(f"offset frequency (Hz), resolution {_hz(rep['res'])}"
                  + ("; components smoothed" if rep["comps"] else "")
                  + (f"; dashed: {lin.get('name', 'linear model')}" if lin else ""))
    fc = f", fc = {_hz(lin['fc'])} (dotted)" if lin else ""
    standard = (f"{rep['name']}: {rep['bid']} at {rep['f0'] / 1e9:.6f} GHz, {jit * 1e15:.1f} fs rms "
                f"({_hz(rep['fmin'])} to {_hz(rep['fmax'])}){fc}")
    ax.set_title(standard if title is None else title, fontsize=10)
    leg = ax.legend(fontsize=7.5, loc="upper right", framealpha=0.92)
    leg.set_zorder(8)
    return ax


def figure(rep, size=(10.5, 5.2), dpi=120, **kw):
    """A file Figure (Agg, no pyplot, so it is safe inside the Qt app). size in inches; dpi 120 suits a page on
    the screen, slides and print need 200 or more. Other keywords go to draw()."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=size, dpi=dpi)
    FigureCanvasAgg(fig)
    draw(fig, rep, **kw)
    return fig


def save_figure(rep, path, **kw):
    """Save the figure to path (the folder is created). Keywords as in figure(): size, dpi, and those of draw()."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure(rep, **kw).savefig(path)
    return path


def save_report(r, d, lib, path, contrib=True, linear=True, parallel=True, parts=None, name=None,
                stop=None, progress=None, secs=None):
    """analyze() and save the figure to path. Returns a summary dict (path, block, f0, jitter,
    components, spurs, fc, and the full report under "rep"), or None (no edges, or abandoned)."""
    rep = analyze(r, d, lib, parts=parts, contrib=contrib, linear=linear, parallel=parallel, stop=stop,
                  progress=progress, name=name, secs=secs)
    if rep is None:
        return None
    path = save_figure(rep, path)
    return {"path": path, "bid": rep["bid"], "f0": rep["f0"], "jitter": rep["jit"], "res": rep["res"],
            "spurs": rep["spurs"], "components": [(c["label"], c["jit"]) for c in rep["comps"]],
            "net": rep["net"], "fc": rep["lin"]["fc"] if rep["lin"] else None, "rep": rep}


def default_path(diagram_path):
    """runs/<diagram name>_pn.png next to the diagram file."""
    p = Path(diagram_path)
    return p.parent / "runs" / f"{p.stem}_pn.png"
