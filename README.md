# PLLSim

A Python port of the thesis cycle-by-cycle time-domain PLL model (`../mainLoop.m`), split into blocks you wire together and edit in a VS Code Dark Modern GUI.

```bash
python3 -m pip install --user -r requirements.txt
python3 pllsim_gui.py                          # opens empty; pick a design under EXAMPLES
python3 pllsim_gui.py examples/spd_pll.json
python3 -m pllsim examples/bbpd_dpll.json      # no GUI: prints the jitter, saves examples/runs/bbpd_dpll_pn.png
```

Every run, from the GUI or the command line, also re-runs each noise source alone and saves a phase-noise figure next to the diagram; the GUI opens it in its own window. See **Phase-noise report** below.

## Installation

PLLSim is not a packaged library: you download the repository and run it in place. It needs Python 3.9 or newer and the five packages in `requirements.txt` (numpy, scipy, matplotlib, pyqtgraph and PyQt5; PyQt6 or PySide6 work in place of PyQt5). The tests, the validation scripts and the figure generators in `docs/` use the same packages.

### macOS and Linux

```bash
git clone https://github.com/emmanestallo/PLLSim.git
cd PLLSim
python3 -m venv .venv                          # optional: keeps the packages out of the system Python
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 pllsim_gui.py
```

Without the virtual environment, install with `python3 -m pip install --user -r requirements.txt`, as in the quick start above.

### Windows

1. Install Python from [python.org](https://www.python.org/downloads/windows/) and tick **Add python.exe to PATH** in the installer.
2. Get the repository: install [Git for Windows](https://git-scm.com/download/win) and clone it as below, or use **Code → Download ZIP** on the GitHub page and unpack it.
3. In PowerShell:

```powershell
git clone https://github.com/emmanestallo/PLLSim.git
cd PLLSim
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python pllsim_gui.py
```

If PowerShell refuses to run `Activate.ps1`, allow scripts for that window with `Set-ExecutionPolicy -Scope Process RemoteSigned` and run it again, or use Command Prompt, where the activation is `.venv\Scripts\activate.bat`.

Every command in this README is written as `python3 ...`. On Windows type `python ...` (inside the virtual environment) or `py ...` instead, and paths may use either slash: `python -m pllsim examples\bbpd_dpll.json`. A command with a variable in front, such as `QT_QPA_PLATFORM=offscreen python3 docs/make_screenshots.py`, becomes two lines in PowerShell:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
python docs/make_screenshots.py
```

### Check the installation

```bash
python3 -m pllsim examples/bbpd_dpll.json      # prints the jitter and saves examples/runs/bbpd_dpll_pn.png
python3 tests/test_vdac.py                     # a few seconds; every line should read PASS
```

### Optional

Rebuilding the slide PDFs in `docs/` (`docs/export_pdf.py`) also needs Chrome or Chromium, which it runs headless. The script looks on the `PATH` for `google-chrome`, `google-chrome-stable`, `chromium` or `chromium-browser`, so on Windows one of those names has to be on the `PATH`. Nothing else in the repository uses it.

## What is in it

| Example | Blocks |
|---|---|
| `examples/bbpd_dpll.json` | the thesis model: Reference → DTC → BBPD → DLF (gear shifting) → DCO → ÷N divider, MASH 1-1 DSM driving N, split-path DTCs with sign-LMS gain calibration |
| `examples/bbpd_dpll_rr.json` | **DTC range reduction**: the bang-bang DPLL with a half-period divider (`dsm` `half = 1`), a DCO with a 47 % duty cycle, one DTC with second- and third-order INL, and the extended LMS learning gain, INL and the duty-cycle offset |
| `examples/spd_pll.json` | sampling PD → gm stage → type-II loop filter (R, C1, C2) → VCO → ÷N divider |
| `examples/sspll.json` | **sub-sampling PLL**: the reference samples the VCO (sspd) → gm, pulsed for T/10 → `lf_vco` (exact continuous-time loop filter + VCO) |
| `examples/rspll.json` | **reference-sampling PLL**: the ÷N edge of `lf_vco` samples a reference sine (spd) → gm, current held for the whole period → `lf_vco` |
| `examples/rspll_frac.json` | **fractional-N reference sampling** with the cycle-average blocks (`loop_filter` + `vco` + registered `divider`): a MASH 1-1 in half-period mode drives the ÷N, and a reference-path DTC (with the thesis INL bow) cancels the quantization error; an LMS calibrates its gain and the 30 % oscillator duty cycle, with a BBPD for the sign. The fractional spur at 300 kHz falls inside the 3.1 MHz loop bandwidth |
| `examples/rspll_frac_slope.json` | `rspll_frac` with the sine sampling PD replaced by the **slope PD** (`slope_spd`: an RC ramp started by the DTC edge and sampled by the divider edge, locking 0.43 ns late at 0.5 V; the LMS takes its sign from the PD's comparator instead of a BBPD); same loop gain, see **Slope sampling PD** below and `docs/PLLSim_guide.md` |

See **Analog sampling PLLs** below for `lf_vco`, the phase-domain linear model, and the cross-check between them.
A full guide to the tool, with `rspll_frac` as the worked reference design and the slope-PD study, is in [`docs/PLLSim_guide.md`](docs/PLLSim_guide.md).

![Sub-sampling PLL in the GUI: the METRICS tab after a run (jitter, noise components, linear model, spurs, and every parameter)](docs/screenshots/sspll_gui.png)

![The phase-noise window of the same run: total (blue), each noise source alone, and the linear model dashed](docs/screenshots/sspll_figure.png)

The oscillator is set by its gain only: **DCO** `f = f0 + kdco·code` (Hz/LSB), **VCO** `f = f0 + kvco·(v − v0)` (Hz/V). The coarse/fine tuning-curve model of `DCOBlock.m` is gone. The oscillator sends a **clock** wire (its period, period jitter and duty cycle) to the **divider**, which counts N periods (or half periods, for DTC range reduction) and outputs the divider edge.

The port was checked against the MATLAB model. Both ran 1.3 M cycles with the LMS turned on at cycle 10⁶:

| | MATLAB | Python |
|---|---|---|
| Jitter, 10 kHz – 100 MHz | 86.0 fs | 86.5 fs |
| LMS gain g1 | 0.8156 | 0.8159 (ideal Tdco/FSR = 0.8160) |
| L(f) at 100 kHz / 1 MHz / 10 MHz | −119.3 / −118.0 / −131.5 | −119.8 / −118.4 / −131.4 dBc/Hz |
| Run time | ~10 s | 5 s |

The only expected difference is the locked DLF code: −52838 in MATLAB and −52431 in Python. The MATLAB DCO is linear in period and the Python one is linear in frequency.

## Using the GUI

- **Blocks:** double-click a block type in the library, or drag it onto the diagram. Select a block to edit its parameters in PROPERTIES. Values take SPICE notation (`190p`, `6.5g`, `100meg`, `2**-12`; `M` is milli, so write `150meg`, not `150M`). Each block shows an icon of what it does, in the colour of its main output wire: a sine in a circle for an oscillator, a low-pass curve for the loop filter, a shifted edge for the DTC, switched capacitors for a sampling PD (`gui/icons.py`). A block type without an icon, such as your own, shows none. What each parameter means and how to choose it is in the slides in [`docs/block_config/`](docs/block_config/README.md).
- **Code:** **double-click a block**, or click the **{ }** in its header, to open its code in a tab. **Ctrl+S** saves the file and reloads the block, and every block of that type picks up the change. F5 also saves open code tabs before it runs. Errors show in OUTPUT and the line is highlighted.
- **Wires:** drag from a pin to a pin. An input has one driver; Delete removes the selection.
  - **Branch a wire (junction):** **Ctrl+drag** from any point of a wire to an input pin, or drag from an input pin and drop it on a wire. The input is then driven by the same output, and a **junction dot** marks where the branch leaves the wire. Drag the dot to slide it along the wire; a branch can itself be branched. Deleting a wire hands its branches to the wire it branched from, or back to the output pin. Wires that only cross have no dot and are not connected.
  - **Move a wire:** drag any segment of it sideways; it snaps to the grid. Dragging the segment at a pin puts a jog next to the pin. A moved wire keeps its segments where you put them when a block moves, and goes along when both of its blocks are dragged together. **Reset Wire Route** (Edit menu, or right-click the wire or a block) routes it automatically again.
- **Rotate and mirror blocks:** select blocks, then **Ctrl+R** / **Ctrl+Shift+R** turn them 90° clockwise / counter-clockwise, and **Ctrl+M** / **Ctrl+Shift+M** mirror them left–right / top–bottom (also in the Edit menu and on the right-click menu). A mirrored divider, with its input on the right and its output on the left, keeps a feedback path short. The pins move and the text stays readable; turning a block routes its wires automatically again. The diagram file saves a block's `rot` (degrees clockwise) and `flip`, a moved wire's `route`, and a branch's `tap` (`on`: the input of the wire it branches from; `at`: the junction); the simulator ignores them.
- **Theme:** **View → Theme → Dark / White**. It switches at once and is remembered for the next start.
- **Plots:** after a run (F5), **click a wire or an output pin** to plot it. Ctrl+click adds another trace. The SIGNALS panel has two views:
  - **Waveform:** digital and voltage signals vs time. Digital values are shown as value / full scale (each port declares its full scale, e.g. the DLF code is divided by 2^(bits−1)).
  - **Spectrum:** the same signals over the last `pn_cycles` cycles. Digital wires are in dBFS/Hz (value / full scale) and voltage wires in dBV/Hz (dB re 1 V²/Hz). **Time wires** (reference, DTC and divider edges) show their **phase noise** L(f) in dBc/Hz at fref, with the rms jitter in the legend. A divider edge reads 20·log₁₀N below the oscillator in band. Clicking a time wire switches to this view.
  - Current and clock wires cannot be plotted.
- **Examples:** the app opens with an empty diagram. Double-click a design under **EXAMPLES** at the top of the side bar (or use **File → Open Example**) to open it. Saving writes back to that example file; use **Save Diagram As…** to keep a copy.
- **Phase noise:** every run (F5) is the run itself, then one re-run per noise source with the others off and one with every random source off (the deterministic noise), in parallel worker processes. The phase noise then opens in its **own window**, like a MATLAB figure: an independent window with a white background and matplotlib's toolbar (zoom, pan, save). It reopens after each run, and **View → Phase-Noise Window** (Ctrl+Shift+P) or **Plot window** brings it back. It is the figure described in **Phase-noise report** below, and the same figure is saved to `runs/<diagram>_pn.png` (**Run → Save the Phase-Noise Figure…** turns that off). Shift+F5 stops a run; a stopped run shows its total only and saves nothing.
  - The method follows `PN_dBc.m`: the divider (or `lf_vco`) keeps the oscillator edges of the last `pn_cycles` reference cycles. Every FFT bin of the total is drawn, so spurs keep their height. A spur closer in than a few resolution bins can't be seen, so raise `pn_cycles` to see it.
  - **Overlay a node:** with the METRICS tab open, click a time wire (e.g. `ref.t`) to draw its phase noise referred to the output (+20·log₁₀N) in the plot window. Ctrl+click adds more; **Clear overlays** removes them.
  - **Smooth total** averages the total in log-spaced bins (it flattens spurs); **Linear model** turns the dashed linear-model curves on and off.
- **METRICS** (the panel tab next to SIGNALS) holds the numbers of the last run and the diagram's parameters:
  - phase noise: oscillator, f0, rms jitter over [fmin, fmax], resolution (fs/nperseg), FFT bin spacing, Hann noise bandwidth, record length;
  - noise components: each source's jitter and share of the total power, next to the linear model's value, and their root sum of squares;
  - linear model: fc, phase margin, noise-only jitter (sampling PLLs);
  - spurs: offset, integrated power (dBc) and peak (dBc/Hz);
  - the simulation settings and every block's parameters.
- Keys: F5 run, Shift+F5 stop, Ctrl+S save, Ctrl+O open, Ctrl+Shift+N new block type, Ctrl+B side bar, Ctrl+J panel, Ctrl+0 fit diagram, Ctrl+R / Ctrl+Shift+R rotate, Ctrl+M / Ctrl+Shift+M mirror. Wheel zooms; dragging the background pans.

## Phase-noise report

After every run (F5 in the GUI, or `python3 -m pllsim`), PLLSim saves `runs/<diagram>_pn.png` next to the diagram file (`runs/` is git-ignored; each run overwrites it). The figure is built by `pllsim/report.py`:

![Phase-noise report of examples/rspll_frac.json: total, single-source runs, deterministic noise, linear model (dashed) and spurs](docs/report_rspll_frac.png)

The figure is the report of `examples/rspll_frac.json` (3 M cycles, seed 1), written by `python3 -m pllsim examples/rspll_frac.json --plot docs/report_rspll_frac.png`. This loop has a BBPD for the sign of its LMS, so its components are shown as they are.

- **Total** (thin blue): L(f) of the oscillator edges from the run itself, every FFT bin, so spurs keep their height.
- **Components** (solid, coloured by source): one re-run per noise source with the others off, plus the **deterministic noise** (grey): the run with every random noise source off, called the no-noise run below. It shows the ΔΣ residue, the DTC and DLF quantization, a DTC's dither sequence and limit cycles. They run in parallel worker processes: the report costs about one run's time plus a few seconds of start-up (`spd_pll`: 0.8 s run, 4 s report; `bbpd_dpll`: 2.5 s and 6 s; `rspll_frac`, 3 M cycles: about 23 s and 27 s). They are smoothed in log bins.
  - Each single-source run also carries the deterministic part. Unless the loop has a BBPD, the loop is treated as linear: the deterministic noise is subtracted from each source edge by edge (every run carries the same deterministic sequence, so t_source − t_no-noise is the source's own edge deviation), before the spectrum is taken, and the legend says so (`ref.pn_dbc minus deterministic noise`). This stays exact when the deterministic part is far above the source, e.g. a fractional-N loop without a DTC, and the components then add up to the total. The box at the top left shows their root sum of squares against the total; it should be close to 100 %.
  - In a bang-bang loop they are shown as they are, and the box says they do not add: the BBPD gain depends on the jitter, and the no-noise run limit-cycles. The report applies this to every diagram with a BBPD, also when the BBPD only gives an LMS its sign, as in the example above: there each run still contains the 52.2 fs of deterministic noise, so the root sum of squares reads 142 % of the total power (net values: [`docs/PLLSim_guide.md`](docs/PLLSim_guide.md), section 4.1).
  - Single-source runs can share one random sequence. The blocks draw their noise from one shared generator, in signal-flow order (a few sources, such as the DTC dither, have their own), and a source that is off may or may not still draw: `reference` skips its draws, `spd` draws with `cs` = 0 as well. In `rspll_frac` the reference-only and the sampler-only run therefore use the same sequence, so their curves carry the same ripple and are not independent samples. The levels are unaffected, and in the total run every source has its own draws.
- **Linear model** (dashed), per source and in total, when `pllsim/linear.py` knows the diagram (the sampling PLLs), with its crossover fc dotted. It includes the white jitter of the DTCs on the sampled edges, and their quantization when it is dithered (grey dashed, next to the deterministic noise that carries it). The dashed curves are not in the legend, which holds the jitter of the timestamp model only; the x label says what they are. The linear model's jitter, per source and in total, is in the METRICS tab.
- **Spurs**: lines at least 10 dB over the local floor, numbered on the plot and listed with their integrated power in dBc (the sum of L·df over the Hann main lobe, minus the floor). This number does not depend on the resolution. The listed frequency is the peak FFT bin, within one bin of the line (301.4 kHz for the 299.8 kHz spur above). Lines are taken strongest first, and the summing window of a weaker line never overlaps that of a stronger one, so the skirt or sidelobes of a strong line on a very low floor are not listed as a second line (`tests/test_spurs.py`).
- **Resolution** in the x label is fs/nperseg, the basis of the Hann noise bandwidth (1.5·fs/nperseg). The FFT bin spacing fs/nfft (in METRICS) is up to 2× finer because of zero padding; it is not the resolution.

Options:

| | |
|---|---|
| GUI | Every F5 run computes the components and shows the figure in its own window; **Run → Save the Phase-Noise Figure (runs/<diagram>_pn.png) After Each Run** (on by default) controls the file. The log and the METRICS tab report the components and the spurs. |
| CLI | `--plot PATH` saves elsewhere, `--no-contrib` skips the extra runs, `--serial` runs them one after another, `--no-plot` saves nothing. |
| Script | `from pllsim.report import save_report; save_report(r, d, lib, "my_pn.png")`. With the default `parallel=True` the script needs an `if __name__ == "__main__":` guard, because the worker processes re-import it. `report_from_curves(...)` builds the same report from stored curves, `save_figure(rep, path, dpi=200)` saves it, and `draw_axes(ax, rep)` draws it on one Axes of a larger figure. |

A block that adds noise but has no `noise = {...}` entry cannot be switched off, so its noise appears in every component and in the deterministic noise.

## Writing a block

Each file in `blocks/` is one block type: a few dictionaries and a `step` function. **New block type…** creates one from this template:

```python
"""Tooltip text."""

inputs = {"x": "voltage"}         # name: kind
outputs = {"y": "voltage"}
params = {"gain": 1.0}            # each one becomes b.gain


def reset(b):                     # optional: before every run
    pass


def step(b, x):                   # once per reference cycle
    return b.gain * x             # one value per output (comma-separated if several)
```

- **`b`** holds the block's parameters (`b.gain`), anything you store on it to keep from cycle to cycle (`b.integ = 0.0` in `reset`, `b.integ += ...` in `step`), and the run settings in `b.sim`: `fref`, `tref`, `n` (cycles), `k` (this cycle), `rng` (seeded numpy generator), `pn_cycles`.
- **Kinds:** `"time"` carries absolute edge times in seconds, `"digital"` a number, `"voltage"` volts, `"current"` amperes, and `"clock"` an oscillator's `(period, rms period jitter)` in seconds, optionally followed by its duty cycle (0..1; 0.5 when absent).
- **Optional extras** in the same file:

  | Line | Meaning |
  |---|---|
  | `defaults = {"N": 43}` | value of an input when nothing is wired to it (otherwise 0) |
  | `fullscale = {"code": 2**19}` | full scale of a digital output in plots (a number, or a function of `b` like `lambda b: 2 ** (b.bits - 1)`); default 1 |
  | `delayed = ["e"]` | these inputs read last cycle's value (LMS error) |
  | `registered = ["div"]` | every reader sees this output one cycle later (oscillators: the PD reads the divider edge on the next cycle) |
  | `noise = {"jitter": 0}` | noise-source parameters and the value that turns each off (used by Contributions). A name that is not in `params` is an internal switch: always on (`b.name` is None), turned off only for the noise components, never shown as a parameter |

- **Feedback loops** need one `delayed` input or `registered` output somewhere in the loop. The canvas marks both with z⁻¹. Without either, the run stops with an "algebraic loop" message.
- A block that keeps `b.edges` (a list of oscillator edge-time arrays, as the divider does) gets a phase-noise plot.
- For speed, pre-draw noise in `reset` as a list (`b.noise = b.sim.rng.standard_normal(b.sim.n).tolist()`) and read `b.noise[b.sim.k]` in `step`.

## Scripting

```python
from pllsim import load_library, load_diagram, run, phase_noise

lib, _ = load_library("blocks")
d = load_diagram("examples/bbpd_dpll.json")
for beta in (16, 32, 64):
    next(b for b in d["blocks"] if b["id"] == "dlf")["params"]["beta"] = beta
    r = run(d, lib)
    f, L, jit, f0 = phase_noise(r.edges["div"], 10e3, 100e6)
    print(beta, f"{jit * 1e15:.1f} fs", r.signals["lms.g1"][-1])
```

`r.signals["block.port"]` holds one value per cycle for every digital or voltage output, and `r.times["block.port"]` the edge times of every time output over the last `pn_cycles` cycles. `r.spectrum(key, fmin, fmax)` returns `(f, dB/Hz, rms)` for any of them (phase noise and jitter for time wires). `r.normalized(key)` divides digital values by their full scale. `r.blocks[id]` is that block's `b`, with its final state.

## Model notes

- **Timing:** one step per reference cycle, as in `mainLoop.m`. The DLF sets the oscillator period for this cycle; the divider counts N of those periods from the last oscillator edge and outputs the divider edge, which the PD reads next cycle (`registered`).
- **Latency of a digital loop:** by default the decision taken at one reference edge sets the oscillator period that follows it, the smallest latency of a sampled loop (D = 0 in the bang-bang PLL literature). The digital path has no further latency unless `dlf.latency` = D is set (integer ≥ 0, default 0, in reference cycles): the code then leaves the filter D cycles after it is computed, and is 0 for the first D cycles. The integrator and the gear selection are not delayed. A negative or non-integer value stops the run. Without noise a first-order bang-bang loop with a step K per decision hunts with a period of 2(2D + 1) cycles and a peak to peak of (2D + 1)·K (`tests/test_latency.py`).
- **Oscillator noise:** the divider adds the period jitter of each of the N periods. When edges are not stored they are added as one draw, √N·σ, which has the same statistics. In the last `pn_cycles` cycles every edge is generated, so the phase noise reaches past fref/2.
- **DSM:** MASH 1-1-1, order 0 to 3. `qacc` is the accumulated error of the N values already applied, so the DTC at cycle k cancels the divider edge that arrives at cycle k. This is the same alignment as `qerr_acc(k-1)` in `mainLoop.m`. With `half = 1` it counts half periods for DTC range reduction (see below).
- **Loop filter:** the gm current flows for the first `duty` fraction of each cycle. Each cycle is integrated exactly (matrix exponential) in `steps` sub-steps, and the VCO gets the cycle-average control voltage.
- **Sampling PD:** samples a sine reference, `v = vcm + amp·sin(2π fref (t_div − t_ref))`, plus kT/C noise.

## Analog sampling PLLs (sub-sampling and reference sampling)

### Timestamp model: `lf_vco`

`blocks/lf_vco.py` holds the gm current pulse, the loop filter and the VCO phase in one block, and steps from one sampling instant to the next. Within an interval the RC network and the VCO phase are solved in closed form (modal solution, `pllsim/ctloop.py`), and every VCO edge is found by Newton iteration on the exact phase. The edge timestamps stay exact when the control voltage moves inside the cycle (a pulsed gm, ripple), which the older `loop_filter` + `vco` + `divider` blocks approximate with a constant period per cycle.

| | Sub-sampling (`examples/sspll.json`) | Reference sampling (`examples/rspll.json`) |
|---|---|---|
| Wiring | `ref.t → lf_vco.stop`, `lf_vco.phi → sspd.phi` | `stop` unconnected; `lf_vco.t → spd.div`, `ref.t → spd.ref` |
| Interval ends at | the reference edge | the N-th VCO edge (the divider edge, N from the `N` input) |
| Sampler output | `amp·sin(2π·phi)`, phi = VCO phase at the reference edge | `amp·sin(2π·fref·(t_div − t_ref))` |
| Gain | `amp` V per rad of VCO phase (no N) | `amp/N` V per rad of VCO phase |
| Lock point | falling crossing, phi = 0.5 (positive gm, kvco) | t_div = t_ref |

Both are closed with `sspd.v`/`spd.v → gm.v` and `gm.i → lf_vco.i`. `i` is a delayed input: the sample taken at one instant drives the current for the interval that follows.

- **Current:** gm·(v − vref) flows for `tp` seconds from the sampling instant; `tp = 0` holds it until the next sample.
- **Loop filter:** C2 in parallel with R + C1, plus an optional R3–C3 section in front of the VCO (`r3 = 0`: none). `c2 = 0` is allowed.
- **Noise:**
  - VCO: white FM with rms period jitter `jitter` per cycle, so L(f) = f0³·jitter²/f². It is a Wiener process in phase, and between sampling instants the edges follow a Brownian bridge.
  - Reference: white edge jitter (the `reference` block).
  - Sampler: kT/C on each sample (`cs` on `sspd`/`spd`).
- **Not modeled:** frequency acquisition (sub-sampling has no frequency detector, so set f0 = N·fref and the block starts at the lock point), gm and resistor noise, flicker noise, sampler tracking and charge sharing, differential samplers, and a pulse that fires some time after the sample (here the current always starts at the sampling instant; a later pulser adds that delay to the loop).

### Phase-domain linear model: `pllsim/linear.py`

The conventions are those of PLLDesigner: phases are in rad of VCO phase, L(f) = one-sided S_φ / 2, and jitter = √(2∫L df)/(2π·f_vco).

    G(f) = kpd · gm · (τ/T) · e^(−jπfτ) · sinc(fτ) · Z(f) · kvco / (j f)        (τ = T: zero-order hold)
    L(f) = Σₙ G(f + n·fref),   H = G / (1 + L)
    reference, sampler:  |H|² · S_in          VCO:  |1 − H|² · S_vco(f) + |H|² · Σ_{n≠0} S_vco(f − n·fref)
    DTC jitter σ:        |H|² · (2π·f_vco·σ)² / fref
    DTC dither:          |H|² · (2π·f_vco·Δ)² · (m/12) / fref,   Δ = fsr/2^bits, m = 2 (rectangular) or 3 (triangular)

- **DTC sources:** `from_diagram` walks upstream from the sampling-time inputs (`spd`/`slope_spd` `ref` and `div`, `lf_vco` `stop` for sub-sampling) through chains of `dtc` blocks, and adds their jitter, and their quantization if dithered, in power. A DTC on the reference path, on the divider path, or several in series all count. Undithered truncation is tonal, so it is not a noise source here (see **DTC dither** below). In a fractional-N design (MASH 1-1 + DTC, 80 fs DTC jitter) the linear `dtc` term reads 26.03 fs and the timestamp model's `dtc.jitter` component 25.89 fs.
- **Multiples of fref:** at f = k·fref one alias term G(f − k·fref) sits at 0 Hz, where Z and the VCO's 1/f are infinite. Alias terms closer than fref·10⁻⁹ to 0 Hz are evaluated there instead, so every source takes its limit (reference, sampler and DTC → 0, because L(0) is infinite in every loop; VCO → its direct part c/f², plus a finite folded part in a type-I loop). Before this, `fmax` = k·fref (the default 100 MHz with a 100, 50 or 25 MHz reference) made every linear jitter NaN.

- **Pulse shape:** the gm pulse enters with its own shape, D·e^(−jπfτ)·sinc(fτ), where D = τ/T, starting at the sampling instant. A full-period hold scaled by D is a different loop: it places the charge T/2 after the sample on average instead of τ/2. At fc/fref = 0.1 with τ = T/10 it reads 45.9° of phase margin where a pulse that starts at the sample (and the timestamp model) gives 55.9°. If the real pulser fires later in the hold phase, model that delay instead.
- **Building it:** `from_diagram(diagram, lib)` builds the model from a PLLSim diagram (`lf_vco` + `sspd`/`spd` + `gm`, or the older `spd` + `loop_filter` + `vco`), with the `dtc` blocks on the sampled edges.
- **Oscillator frequency:** in reference sampling the model runs at f_vco = N̄·fref, with N̄ the mean ratio of the `dsm` that drives `lf_vco.N` or `divider.N`, its fraction rounded as the DSM rounds it (n_int + round(frac·2^bits)/2^bits; with the older blocks in half mode the word of 2·frac). f_vco sets the oscillator's level f_vco³·σ², the PD gain per rad (kpd = amp/N̄, for a slope PD K/(2π·f_vco)) and the conversion to seconds. Before 2026-12-15 the older blocks took n_int alone: at N̄ = 40.3 the oscillator term read 0.7 % low and the crossover 0.7 % high. Sub-sampling uses round(f0/fref).
- **Methods:**
  - `contributions(f, "sd" | "ct")`: L(f) per source, sampled-data or continuous-time.
  - `sampled_contributions(f)`: the VCO phase sampled at kT.
  - `metrics()`: fc and phase margin.
  - `jitter(S, f)`: rms jitter of a density.
- **In the GUI:** the phase-noise window overlays the sampled-data linear model, each source and the total, dashed and without legend entries (METRICS → **Linear model** turns it off), and METRICS lists its jitter per source, fc and the phase margin.

  ![Reference-sampling PLL: timestamp model (blue), each noise source alone, and the linear model dashed](docs/screenshots/rspll_figure.png)

### Cross-check

```bash
python3 tests/test_ctloop.py     # propagator vs a hand-written ODE (DOP853, rtol 1e-13)
python3 tests/test_linear.py     # linear model vs kT/C test vectors (Gao JSSC 2009, Sharma JSSC 2019), multiples of fref, DTC sources
python3 tests/test_dtc_dither.py # DTC dither: statistics, spurs, contribution runs, closed loop vs the linear model (~30 s)
python3 tests/test_spurs.py      # spur finder on synthetic tones: one tone gives one entry, two separate lines two (~1 min)
python3 tests/test_step.py       # noise off, reference phase step: timestamp model vs 1/(1+L(z))
python3 tests/crosscheck.py --plots docs/sampling_crosscheck    # noise, 8 cases x 3 sources (~10 min)
python3 tests/test_latency.py    # digital loop: dlf latency 0 to 3 in a first-order bang-bang PLL, limit cycle and jitter (~10 s)
python3 tests/test_band_scatter.py   # scatter of a band of a spectrum estimate: closed forms and Monte Carlo (~10 s)
```

The cases are sub-sampling and reference sampling at fref = 150 MHz and N = 43, each with fc/fref ≈ 0.01 and 0.1, and with the current either held for the whole period or pulsed for T/10 (`tests/cases.py`).

| Check | Result |
|---|---|
| Propagator vs ODE (6 filters, pulsed and held) | edge times within 2e-23 s, phase within 2e-14 cycles |
| Linear model vs published kT/C vectors | SSPD: −133.27 dBc/Hz for the example of Gao et al., JSSC 2009, eq. (14) (55 MHz, 0.4 V, 10 fF, single-ended; printed as −133). RS-PD: −134.18 dBc/Hz for Sharma and Krishnaswamy, JSSC 2019, eq. (4) at N = 48 (differential); the paper prints −134.9, which eq. (4) gives at N = 44.2 (that is 2.21 GHz/50 MHz; the paper's footnote 5 states N = 48 for its 2.21 GHz normalization) |
| Linear model vs a second-hand kT/C vector | SSPD −133.83 dBc/Hz (40 MHz, 0.5 V, 5 fF, differential); not in the paper of Gao et al. |
| Reference step, noise off (12 cases, including R3–C3 and no-C2 filters) | within 1.8e-6 of the step, which is float rounding of the absolute times |
| A: VCO phase at kT, 1M cycles, vs `sampled_contributions` (24 runs) | max \|z\| 2.9, mean error −0.04 to +0.06 dB |
| B: VCO-edge L(f) from 0.5 MHz to 3·fref vs the sampled-data model (24 runs) | max \|z\| 3.3, ≤ 1.3 dB per group at K = 42 Welch segments; jitter within ±2.3 % |
| B: the same against the continuous-time model | up to 4.5 dB off in the fc/fref = 0.1 loops (VCO folding, images at n·fref); jitter 261 fs vs 275 fs in `ss_wide_pulse` |

z is the group error divided by the estimator scatter (`pllsim.band_scatter`: the correlation between the bins of overlapping Hann segments, each bin weighted by its predicted density), and every case runs with its own seed. The sub-sampling and reference-sampling cases are sized to the same G(f), so the matrix is four loop shapes in two architectures. The plots are in `docs/sampling_crosscheck/`.

Both examples also lock from a frequency offset (`rspll` from ±10 MHz, `sspll` from ±1 MHz) to 6.45 GHz, with the same jitter as when they start in lock.

The older blocks in `examples/spd_pll.json` (cycle-average `loop_filter` + `vco` + `divider`) match a continuous-time solution at the sampling instants to 0.003 % in integer-N (independent review). In fractional-N with a held gm current they are not exact there: the current flows from divider edge to divider edge, N_k·Tvco, and `loop_filter` replaces that by T_ref (see **Fractional spurs**). The VCO phase between divider edges, however, is a straight line. Their reference and sampler noise at the VCO output therefore matches the exact model only up to about fref/15. It is 1.7 dB low at 36 MHz and 5.8 dB low at 57 MHz (fref = 150 MHz), and wrong above fref/2. `loop_filter` also rounds `duty` to a multiple of 1/`steps`, so a duty of 0.1 runs as 0.125.

### Fractional spurs

`examples/rspll_frac.json` is a fractional-N reference-sampling PLL built from the cycle-average blocks: `spd` → `gm` → `loop_filter` → `vco` → registered `divider`:

- **Divider:** a MASH 1-1 (`dsm`, order 2) sets N each cycle on `divider1.N`. With `half` = 1 it counts half periods (DTC range reduction, below), so the quantization error stays within about ±0.5 VCO periods. The VCO duty cycle is 0.3, which moves the falling edges by −0.2·Tvco = −31 ps.
- **DTC:** a reference-path DTC delays the reference by the accumulated quantization error, which cancels it at the sampler.
  - The error is `dsm.qacc`. The divider output is registered, so the sampler at cycle k reads the edge built from the N values already applied, which is what `qacc` holds (see below).
  - FSR is 180 ps, with 10 bits (LSB 176 fs) and the thesis INL bow a2 = −8.65e-3.
  - `gain = offset` = 0.456, which is Tvco/fsr for an FSR of 340 ps, not for 180 ps. The LMS makes up the difference, but the code leaves the range 0…1 on the low side. This inconsistency of the example is open: [`docs/PLLSim_guide.md`](docs/PLLSim_guide.md), section 9, item 1.
- **Calibration:** `lms1` sits between `dsm.qacc` and the DTC code and takes its sign from a BBPD (`bbpd1`) on the DTC and divider edges. It learns the DTC gain (g1 from 1.0 to 1.901; Tvco/(gain·fsr) = 1.889) and the duty-cycle term (gdc = −0.380; (duty − 0.5)·g1 = −0.380).
- **Loop:** R = 3 kΩ, C1 = 100 pF, C2 = 7 pF, gm = 1 mS, KVCO = 100 MHz/V: crossover 3.09 MHz, phase margin 55.7° (linear model). `vco1.f0` = 6.44 GHz sits 10.3 MHz under the channel; the loop pulls it in.
- **Channel:** frac = 0.002, so the fractional spur sits at α·fref = 299.8 kHz, inside the loop bandwidth. A run of the file as committed (3 M cycles, seed 1) gives a jitter of 139.2 fs (10 kHz–100 MHz), 52.2 fs without random noise, and spurs of −57.9 dBc at 301 kHz and −63.8 dBc at 597 kHz. These are the numbers of the guide's section 4.1.
- **Accuracy at the sampling instants:** these blocks are exact in integer-N only. In fractional-N the held gm current flows from divider edge to divider edge, N_k·Tvco. `lf_vco` integrates over that time; `loop_filter` replaces it by T_ref and so omits the hold-time modulation. On the loop of `tests/fracspur.py` (crossover 1.42 MHz, spur at 299.8 kHz, noise off) the odd spur harmonics then read about 0.8 dB high; harmonics 1 to 3 in dBc:
  - `lf_vco`: −57.9 / −68.4 / −76.6 (`tests/fracspur.py`)
  - prediction with a fixed T_ref: −57.1 / −68.4 / −75.8 (`tests/fracspur.py`)
  - cycle-average blocks: −57.08 / −68.52 / −75.73 (independent review)
- **Accuracy out of band:** these blocks read reference and sampler noise low above about fref/15 (see the cross-check above); in the figure of **Phase-noise report** the reference component drops under its dashed linear model above about 30 MHz. For the out-of-band spectrum use `lf_vco` with `dsm.qnext`, as `tests/fracspur.py` does.

Two thesis blocks gained backward-compatible options, and `examples/bbpd_dpll.json` runs bit-identically with them:
- `dsm` has a `qnext` output: the accumulated error including this cycle's N, because `lf_vco` reads its divider edge in the same cycle. `qacc` is for the registered `divider` block. With noise and INL off, and the DTC calibrated, the time error at the sampler shows which one fits:
  - `lf_vco` (tests/cases.py `frac_diagram`): constant to 0.0003 fs with `qnext`; wiring `qacc` instead leaves 316–467 ps.
  - registered `divider` (`examples/rspll_frac.json`): `qacc` leaves 242 fs peak-to-peak, set by the 10-bit DTC step (180 ps/1024 = 176 fs; 0.25 fs with a 20-bit DTC); wiring `qnext` instead leaves 159 ps. (LMS frozen at g1 = Tvco/(gain·fsr), gdc = (duty − 0.5)·g1.)
- `dtc` has an `offset` parameter (in full scales), so the delay stays positive.

**Prediction.** The loop is linear, and the nonlinearity sits in the open-loop DTC residual r_k = DTC delay − ideal delay. These spur checks use their own `lf_vco` version of this loop (`tests/cases.py`, `frac_diagram`, crossover 1.4 MHz), not the example file. `tests/fracspur.py` computes r_k bit-true from the DSM sequence and passes 2π·f0·r_k through |H|² as a sampled input, on top of the linear model's noise. The spur lines are compared as integrated power: the sum of L·df over the window's main lobe, minus the local floor.

```bash
python3 tests/fracspur.py --controls --plot docs/fractional_spurs.png    # gm current held for the period
python3 tests/fracspur.py --pulsed                                        # gm pulsed for T/10
```

![Fractional spurs: in band (300 kHz) they pass the loop, out of band (15 MHz) the loop removes 28.5 dB](docs/fractional_spurs.png)

Integrated spur power in dBc, with the timestamp model's random noise off, so every line clears its floor:

| Channel | Spur | Open-loop residual | Predicted (×\|H\|²) | Timestamp, gm pulsed T/10 | Timestamp, gm held |
|---|---|---|---|---|---|
| in band, 299.8 kHz | 1st | −58.0 | −57.1 | −57.1 | −57.9 |
| | 2nd | −70.1 | −68.4 | −68.4 | −68.4 |
| | 3rd | −77.2 | −75.8 | −75.9 | −76.6 |
| out of band, 15.0 MHz | 1st | −57.9 | −86.4 | −86.1 | −87.2 |
| | 2nd | −69.7 | −110.4 | within 1 dB of the floor | within 1 dB of the floor |

What this shows:
- **In band, the spur passes at full strength.** |H|² is +0.9 dB at 300 kHz (closed-loop peaking).
- **Out of band, the loop removes 28.5 dB.** The same −58 dBc residual line comes out at −86 dBc at 15 MHz.
- **The linear noise model alone cannot show the spur.** The bit-true residual through |H|² predicts it.
- **Pulsed gm matches exactly.** The spur transfer is +0.96 dB against |H|² = +0.95 dB.
- **Held gm reads up to 0.8 dB low, and that is physics.** When the gm current is held for the whole period, the charge per sample is gm·v·N_k·Tvco. N_k follows the MASH state, which is also what sets the DTC residual. That correlated hold-time modulation is outside the linear time-invariant model, and the timestamp model shows it.
  - Control: a fixed pulse of 0.9·T (with gm scaled by 1/0.9) is shorter than the shortest interval, 42·Tvco ≈ 0.977·T, so its length doesn't change. It matches |H|² exactly in band (0.00 dB) and within 0.14 dB out of band. Held: −0.84 and −0.77 dB.
- **Attribution:**
  - With a2 = 0, the open-loop residual times |H|² predicts the lines at α·fref at about −113 dBc (10 bits) and −163 dBc (20 bits). In the timestamp runs they fall below the noise-off floor (about −86 and −141 dBc). Either way, the INL bow causes the fractional spurs.
  - In the open-loop residual, the lines near 10 and 20 MHz stay unchanged at a2 = 0 and disappear at 30 bits, so they are 10-bit DTC quantization spurs. They are out of band, so the loop filters them.

**Moving the spur:** change `dsm.frac`. In half-period mode the word is that of 2·frac, so the spur is at round(2·frac·65536)/131072 · fref. Nothing else has to change: the loop pulls the VCO in and the LMS adapts the DTC gain. At frac = 0.1 it pulls in 25.0 MHz and locks (jitter 130.7 fs, 3 M cycles). For a start on the channel, also set `vco1.f0` = N̄·fref.

In the phase-noise window, the dashed linear model is the noise model only: reference, VCO, sampler and DTC jitter (and a dithered DTC's quantization). The 300 kHz spur and the DTC lines above it are the DTC residual that overlay leaves out; they are not a model mismatch.

![Screenshot of the earlier 340 ps version of rspll_frac.json, not the committed file: fractional spur at 300 kHz above the linear (noise-only) model; the deterministic noise (grey, "no random noise" in this earlier legend) carries it](docs/screenshots/rspll_frac_figure.png)

This screenshot shows the earlier version of the example (340 ps DTC, no LMS, 138.9 fs), not the committed file, and the earlier legend: the deterministic noise is called "no random noise" there, and the linear model has entries of its own. The report of the committed file is the figure of **Phase-noise report** above.

The screenshots are regenerated with `QT_QPA_PLATFORM=offscreen python3 docs/make_screenshots.py`, which draws the committed file also in place of this earlier one.

### DTC dither

Without dither the DTC truncates, x = floor(u)/2^bits with u = (gain·code + offset)·2^bits, and the error floor(u) − u is a fixed function of the code. A code that follows the ΔΣ accumulator makes it periodic, so it comes out as **spurs**. For example, a 450 ps, 11-bit DTC with a 1 % gain error, cancelling a MASH 1-1 at frac = 0.2371 (f_ref = 100 MHz, f_c = 2.5 MHz), shows a −64 dBc line at 5.35 MHz. `dtc.dither` adds a dither d before the floor, x = floor(u + d)/2^bits, as an on-chip pseudo-random sequence would:

| `dither` | d (LSB) | error mean | error variance (LSB²) | linear model |
|---|---|---|---|---|
| 0 (default) | none | −frac(u); −½ LSB averaged over a busy code (a constant delay) | deterministic, tonal | not a noise source |
| 1 rectangular | uniform on [0, 1) | 0 | r(1 − r) for residue r = frac(u); 1/6 = 2 × 1/12 averaged over a busy code | m = 2 (an average) |
| 2 triangular | U + U′ − ½ on [−½, 3/2) | 0 | 1/4 = 3 × 1/12 for every code | m = 3 (exact) |

- **Same in every run.** The sequence comes from the block's own generator, seeded by the run's seed and the block id (crc32), so it does not touch the shared generator and is identical in every contribution run. It is part of the digital signal path, like the ΔΣ, so it is not in the block's `noise` dict: it stays in the "deterministic noise" run, and the edge-by-edge subtraction removes it exactly from each random source. Listing it as a noise source would be wrong, because the dither replaces the truncation error instead of adding to it.
- **Saturation.** With `sat = 1`, keep the code 1 LSB (rectangular) or 1.5 LSB (triangular) inside the range, or the clip biases the dithered codes at the ends.
- **`dither = 0` is unchanged.** It makes no draws, and `tests/fingerprint.py` stays bit-identical.

`python3 tests/test_dtc_dither.py` checks:

| Check | Result |
|---|---|
| fixed code u = 100 + r, r = 0, 0.3, 0.5 (400 k samples) | mean and variance as in the table, within 0.004 |
| open loop, the MASH 1-1 code above | lines ≥ 10 dB over the floor without dither; none with triangular dither, whose level is (2π·f0)²·(Δ²/4)/fref within 0.02 dB |
| contribution runs | identical dither in the full and the no-noise run; the reference component is the same with and without dither (0.00 %) |
| closed loop, `lf_vco` RS-PLL, 6-bit DTC, ideal gain, no INL: no-noise run vs the linear `dtc quantization` source, 50 kHz–1 MHz | triangular +0.31 dB, rectangular −0.08 dB |

## Slope sampling PD

`blocks/slope_spd.py` is a drop-in for `spd` (same `ref`, `div`, `v` ports, plus a comparator output `e`): the resistive (RC) slope sampling PD of Wu et al. (JSSC 2019, Sec. IV-B: "an RC charging for ramp generation") and PoliMi (Mercandelli et al., JSSC 2022: pMOS switches charging the sampling capacitor from Vdd). The reference-path edge (after the DTC) connects a resistor `r` that charges the sampling capacitor `cs` toward the rail `vdd`; the divider edge disconnects it, so `cs` holds a voltage set by the phase difference:

    v = vdd + (v0 − vdd)·exp(−(div − ref)/(r·cs))      v0 when the divider edge comes first (no charge)

- **Lock and gain.** The loop locks where the sample equals `gm.vref`: the on-time at lock is t_res = r·cs·ln((vdd − v0)/(vdd − vref)) and the gain is the slope there, K = (vdd − vref)/(r·cs) V/s (Wu et al.'s K_slope). Set the comparator threshold `vth` to `gm.vref`. `examples/rspll_frac_slope.json` uses r = 1061 Ω into 1 pF from v0 = 0.25 V toward vdd = 1 V: 0.4712 V/ns at the 0.5 V lock level (the sine PD's gain, 2π·fref·0.5 V), t_res = 0.43 ns. The ramp bends toward vdd; with a DTC in front the sample only moves by the DTC's residual and the bend is negligible (Wu et al.).
- **Nine parameters:** `r`, `cs`, `ch` (hold capacitor, 0 = none), `v0`, `vdd`, `vth`, `temp`, and `gamma` (default 0) and `veff` (default 0.2 V) for a current-source ramp. A falling ramp (vdd < v0, a discharge as in Liu et al., JSSC 2026) has a negative gain.
- **Noise, always on:** the reset's kT/cs decays through r while the resistor's noise builds up, so the ramp's noise is exactly **kT/cs at any t_res** (Liu et al., eq. 24).
- **Current-source ramp (`gamma` > 0):** model the source as an RC toward a far rail (`vdd` = I·r_o, `r` = r_o) and set `gamma`, the channel-noise factor, and `veff`, the source's overdrive (g_m = 2I/V_eff). The block then adds the source's channel noise integrated on `cs` over the on-time, var = 4kT·γ·I·dt/(V_eff·cs²) with I = |vdd − v0|/r, so the ramp's total at lock is kT/cs·(1 + 4γ·K·t_res/V_eff) (Jin et al., JSSC 2024, eq. 1; K·t_res is the swing to the lock point). The current is taken at the start of the ramp and the term is not filtered by r, which holds to first order in t_res/τ. The draws come from the block's own generator, so `gamma` = 0 is bit-identical to the block without it and switching it on changes no other block's random numbers. The kT/C of sharing `cs` into `ch` is λ·kT/ch on the hold, kT·(1/cs + 1/ch) referred to the sample, so the smaller capacitor sets it; it is not kT/(cs + ch), and it is checked against a circuit simulation. The sharing also puts a first-order IIR λ/(1 − (1−λ)z⁻¹), λ = cs/(cs + ch), in the loop. None of them has an on/off parameter. A run's noise components still show them apart (`spd.rst`, `spd.res`, `spd.isrc` for the current source, `spd.ktc`): they are internal noise switches, which only the contribution runs turn off (a block lists them in `noise` without listing them in `params`).
- **Far from lock** a late divider edge reads close to vdd and an early one v0, both with the right sign, so this model acquires from any frequency offset; real designs pair this detector with a separate frequency-acquisition loop.
- **Comparator** `e` = sign of the sample against `vth` (+1 when the divider edge is late): the phase-error sign the LMS needs. A BBPD on the DTC and divider edges does not work with a slope PD, because at lock the divider edge is t_res late.
- `pllsim/linear.py` knows it (`slope_lock`, `pd_model`): K and the noise at the lock point, the IIR in the loop gain, and `ramp resistor`, `ramp reset`, `ramp current source` (with `gamma` > 0) and `sampler` sources in the dashed linear model.

```bash
python3 -m pllsim examples/rspll_frac_slope.json
python3 tests/test_slope_spd.py            # closed forms, Euler-Maruyama noise, current-source term, paper equations, step response (~1 min)
python3 tests/slope_crosscheck.py          # timestamp vs sampled-data model, 5 sources x 2 loops (~5 min)
python3 docs/slope_spd_study.py all        # characteristic, noise vs cs and t_res, pull-in (docs/slope_spd/)
python3 validation/f13_slope_papers.py     # in Mercandelli 2022, Wu 2019 and Yang 2025 loops (~3 min)
python3 validation/f14_wu2019_rc.py --plot # Wu 2019 rebuilt with it: loop, noise, KDTC + DCC through the comparator (~1 min)
```

`validation/blocks/ramp_spd.py` (Wu et al.'s two-stage ramp sampler parameterized by a linear K_slope) stays a validation fixture. Details, the checks against Wu et al. and Liu et al., the sine-vs-slope comparison and the sizing are in [`docs/PLLSim_guide.md`](docs/PLLSim_guide.md), section 5.

## Voltage-domain QE cancellation (`vdac`)

`blocks/vdac.py` is the voltage analogue of `dtc`. In a fractional-N sampling PLL without a DTC, the divider edge reaches the slope PD early or late by the ΔΣ quantization error q·T_vco, so the sample moves by about K·q·T_vco. `vdac` sits between `slope_spd.v` and `gm.v` and subtracts a DAC voltage set by the same code, so the gm stage sees the sample with the error removed. It stands for a capacitor DAC on the sampling capacitor or a DAC on the other gm input.

    u = (gain·code + offset)·2^bits,   x = floor(u + d)/2^bits,   y(x) = x + a2·x² + a3·x³
    v_out = v_in − pol·fsr·(y(x) − y(center)) + noise

- **Code path:** the DTC's, with the same quantization, saturation (`sat`) and dither (`dither` 0, 1, 2; own generator seeded by the run seed and the block id). With the code in oscillator periods (`lms.d` or `dsm.qacc`), `gain` = K·T_vco/`fsr` matches the DAC to the ramp, and `offset` = `center` = 0.5 keeps x inside 0…1. The DAC voltage at x = `center` is zero, so the sampler's lock point does not move.
- **Comparator:** `e` = +1 when (v_out − `vth`)·`pol` ≥ 0, else −1. Wire it to `lms.e`: `slope_spd.e` is taken before the cancellation and still carries the quantization error. This comparator is ideal; for one with offset, noise and a threshold servo use `cmp` (below).
- **`cmp`, a separate comparator** (`blocks/cmp.py`): input `v`, outputs `e` (±1) and `th` (the servo state used this cycle, V). Each cycle c = +1 if v + noise − `vth` − `vos` − th ≥ 0 else −1, `e` = `pol`·c, then th ← th + `muth`·c. The servo settles where vth + vos + th is the median of v, so wired in parallel with the gm stage (from `vdac.v`, `slope_spd.v` or, folded, `pswap.v`) the comparator's own offset and the gm offset drop out of `e`; its time constant is σ/(`muth`·√(2/π)) cycles for a residue of rms σ, and the threshold dither it leaves changes decisions only. `muth` = 0 is a fixed threshold. `vn` (input noise, V rms) is drawn from the shared generator only when > 0. Parameters (defaults): `vth` 0.5 V, `vos` 0, `muth` 0, `th_0` 0, `pol` +1, `vn` 0. The linear model ignores it (it changes decisions only).
- **Noise:** `vn`, white voltage noise per sample at the output (the DAC's thermal noise plus the input-referred noise of the stage after it), vn/K in time. It is drawn from the shared generator only when `vn` > 0. The linear model adds it as a white `vdac` source referred to the sampled voltage (exact without a hold capacitor, in band with one).
- **Complementary pair (`comp` = 1):** two DACs, the P side at x and the N side at 1 − x, read differentially: y_c(x) = (y(x) − y(1 − x) + y(1))/2. The even-symmetric bow about x = ½ cancels into a gain (y_c = (1 + a2)·x for a3 = 0); the odd part (a3) stays. `comp` = 0 (default) is unchanged.
- **Parameters (defaults):** `fsr` 0.5 V, `bits` 10, `gain` 0.5, `offset` 0.5, `center` 0.5, `a2` 0, `a3` 0, `sat` 0, `vn` 0, `dither` 0, `vth` 0.5 V, `pol` +1 (−1 for a falling ramp), `comp` 0.
- **Not modelled:** DAC settling and glitches, code-dependent loading of the reference or of the sampling capacitor (a capacitor DAC changes the sampler's capacitance with the code), DAC flicker noise, comparator noise and offset.

```bash
python3 tests/test_vdac.py                 # cancellation of an ideal ramp, LSB, noise, INL, comparator, dither, linear model (a few seconds)
```

## Sign-folded sampler (`fold_spd`, `pswap`, `fold_lms`)

A slope sampler that cancels the ΔΣ error after the sampler (`vdac`) must cover the whole error span with its ramp. The ΔΣ knows the sign of the centred error u in advance, S = sgn(u). The sign-folded sampler starts the ramp with whichever edge comes first and samples it with the other one, delayed by a fixed t0, so the on-time is |u|·T_vco + S·ε + t0 (ε: the loop's time error): the ramp covers half the span, at twice the slope in the same voltage window. A unipolar DAC subtracts a voltage proportional to |u|, and a polarity swap multiplies the residue by S before the gm stage, so the loop sees the slope with one sign in both modes.

    fold_lms:  u = q − qc + gdc·(h − ½),  s = sgn(u),  d = g1·|u| + g2·b2 + g3·b3 + gos     (unipolar code to vdac;
               centred = 1: g1·b1 in place of g1·|u|;  per-mode terms: + s·(h1·b1 + h2·b2))
    fold_spd:  on = s·(div − ref) + t0 + s·skew/2 (+ jitter jt0);  v = v0 + Σ_sides (vdd − v0)(1 − exp(−on·(1 + s·kmode/2)/τ_i))
    vdac:      v_r = v − fsr·(y(x) − y(center)),  e = sgn(v_r − vth)   (the folded-domain sign)
    pswap:     v_out = vref + s·(v_r − vref) + s·vos_post                (to gm)

- **`fold_spd`:** the RC ramp of `slope_spd` (an RC toward a far rail, or a current source with `vdd` = I·r_o), one side or a complementary pair (`sides` = 2, the second side with slope mismatch `kmis`). An on-time ≤ 0 (wrong edge order) reads v0 and is counted in `nwrong`. Noise per side as `slope_spd` (`rst`, `res`, `isrc` internal switches, independent between the sides) and the delay jitter `jt0` on the on-time (a parameter, a time-domain source). Slope at |u| = 0: K = (vdd − v0)·exp(−t0/τ)/τ per side. With `s` unconnected it is an ordinary slope sampler whose stop edge is delayed by t0. **`kmode`** is the relative difference of the ramp rate between the two modes (the modes may charge the capacitor through different switches): 1/τ_S = (1 + S·kmode/2)/τ for every side, used for the ramp, the decay of the reset noise and the build-up of the resistor noise; the current-source noise scales with the mode's current. To first order the sample in mode S moves by S·(kmode/2)·(on/τ)·(vdd − v0)·exp(−on/τ), which after the swap is an error of |u| alone. The loop takes its mean as a static phase error; the rest, (kmode/2)·A_L·κ·exp(−κ|u|)·(|u| − ã) per side (A_L = (vdd − v0)·exp(−t0/τ), κ = T_vco/τ, ã = E[|u|·exp(−κ|u|)]/E[exp(−κ|u|)]), comes out near an integer channel as a spur at the first accumulator's sawtooth frequency; the per-mode terms of `fold_lms` cancel it. On the study's RC ramp (κ = 0.82) it is 7.0 fs rms at the detector per 0.1 % of `kmode`. The linear model ignores `kmode` (the slope averaged over both modes changes only in second order); `kmode` = 0 (default) is bit-identical to the block without it.
- **`pswap`:** the polarity swap about `vref`; `vos_post` is an offset of the swap itself, after the comparator `vdac.e`, which the offset loop cannot see unless the comparator sits after the swap (`epost`, below).
- **`fold_lms`:** sign-error LMS in the folded domain, with the comparator `vdac.e` taken before the swap. Terms on |u| orthogonalized over its running distribution (b1 = |u| − E|u|, b2 = |u|² without its projection on 1 and |u|, b3 = |u|³ without its projection on 1, |u|, |u|²), one offset term (`gos`), and the duty estimate `gdc` applied to u before the fold, learned from S·(h − ½); it settles at duty − 0.5. All update signs are + (derived in the docstring from the signal path, and checked by `tests/test_fold.py`: each coefficient returns from a perturbed start, and moves away with the comparator inverted).
- **Closed loop: `fhp`.** The PLL tracks the in-band part of the folded residue, so the comparator sees S·E(z){S·r} (E = 1/(1 + L)) instead of r. Near an integer channel S follows the MASH's slow first-accumulator sawtooth (at frac = 0.002, f_ref = 200 MHz, half-period divider: 20 % of the power of S and 90 % of that of S·(h − ½) lie inside a 1.5 MHz loop bandwidth). The plain update then loses its gradient and, from a cold start, runs away (measured: g1 1.00 → 1.057 in `tests/test_fold.py`, about 2 ps rms); it converges from a warm start or with a ten times narrower loop. With `fhp` > 0 every regressor is passed through two first-order high-pass sections at `fhp` before the correlation (filtered-x LMS), which makes every mode of the mean update positive; `fhp` ≈ fc/3 works for a type-II loop with 60° phase margin. `fhp` = 0 (default) is the plain update.
- **Centred code: `centred` (for experiments; the default is the better choice in closed loop).** The gain is updated against the centred b1 = |u| − E|u|, but by default the code uses |u|. With `centred` = 1 the code is g1·b1 + g2·b2 + g3·b3 + gos (b1 unfiltered, as b2 and b3). That removes the anti-correlation of g1 and gos and lowers the spread of gos, but it does not make the loop quieter: after the swap the default gain term is dg1·S·|u| = dg1·u, the ΔΣ error itself, which is noise-shaped, while the centred term is dg1·(u − E|u|·S), whose second part follows the mode pattern S and lies in band near an integer channel (measured in a folded RC loop at N = 40.002 with only the gain loop adapting: 0.44 fs of output error with the default code, 7.94 fs centred). Keep `centred` = 0 and make the offset loop (`muos`) much slower than the gain loop. The two forms span the same codes (gos(centred) = gos + g1·E|u|, so a start equivalent to g1 = 1, gos = 0 is gos_0 = E|u|, 1/6 for MASH 1-1 in half-period mode); they differ by g1·(E|u| − m1) while the running mean m1 settles. Measured in the noisy open-loop bench of `tests/test_cmp.py`: corr(g1, gos) −0.52 → −0.09, std(gos) 8.0·10⁻⁵ → 5.8·10⁻⁵. `centred` = 0 (default) is unchanged.
- **Comparator after the swap: `epost`.** The default comparator `vdac.e` sits before the swap, so its threshold offset reaches the gm stage with the sign of S and nothing removes it (a 0.5 mV offset: −57.8 dBc at 801 kHz and +11 fs in `tests/test_cmp.py`), and it does not see `vos_post` or a gm offset. With `epost` = 1, `fold_lms.e` takes a decision e_p made after the swap (`cmp` wired from `pswap.v`, `cmp.vth` = `pswap.vref`, threshold servo on) and the block folds it with the S of the cycle it belongs to: e_f = S·e_p in every update. The servo puts the threshold at the median of the gm input, which the type-II loop holds at the gm zero, so the comparator and gm offsets drop out; E[e_f] is then proportional to the S-patterned offset at the gm input (residue offset plus `vos_post`), which the offset loop drives to zero (gos settles higher by `vos_post`/G_D, G_D = `vdac.fsr`·`vdac.gain`). With no offset, no noise and `muth` = 0 it is bit-identical to `epost` = 0 with `vdac.e`. `epost` = 0 (default) is unchanged.
- **Per-mode terms: `muh1`, `muh2`, `h1_0`, `h2_0`.** A gm offset V_g makes the type-II loop lock with a static phase error ε0 = V_g/K_d. On a curved ramp the sample then moves by K(|u|)·ε0, which after the swap is V_g·(1 + x(|u|)) with x = K/E[K] − 1 the relative slope variation: an error ε0·x(|u|) with no S in front, which no code of |u| alone can cancel (the code reaches the gm input as S·G_D·d). Near an integer channel its part that follows the first accumulator's sawtooth is a spur (an RC ramp with 9 % slope variation, 2 mV single-ended: about −59 dBc at 800 kHz). The per-mode terms add S·(h1·b1 + h2·b2) to the code (b1, b2 the block's orthogonal terms, unfiltered; one polynomial per mode, g_i ± h_i), which after the swap is −G_D·(h1·b1 + h2·b2) without S. Update with the folded decision against last cycle's S·b_i, h_i += `muh_i`·e_f·S·b_i, or S·HP(b_i) with `fhp` > 0 (the per-mode part reaches the gm input without S, so the high-pass acts on b_i itself, with its own state). For a symmetric error distribution the new terms are orthogonal to the others and have the time constants of g1 and g2. Nominal h_i = s_i·V_g/G_D with s_i the regression slopes of x on b_i (RC ramp with κ = T_vco/τ = 0.82, MASH 1-1 in half-period mode: s_1 = −0.795, s_2 = +0.321; with G_D = K_d·T_vco that is s_i·ε0/T_vco). In the open-loop bench of `tests/test_cmp.py` (that ramp, 5 mV) they settle within 1.2 % and 9 % of nominal and take the residue after the swap from 0.50 mV to the DAC quantization (0.141 mV). The update starts with the others (`start`); in a fresh block the h-update first runs off while the running moments of |u| settle, so it should not start before them. All four 0 (default): bit-identical to the block without them.
- **Linear model:** `from_diagram` knows the folded loop: the PD slope is the sides' slope summed and averaged over the |u| distribution of the DSM (2.8 % below sides·K at |u| = 0 for the design in the study folder), with the ramp's `ramp reset`, `ramp resistor`, `ramp current source` and `t0 jitter` sources averaged over the same on-times, and the `vdac` source.
- **Not modelled:** the ramp start near on = 0 (switch turn-on, charge injection), comparator metastability, a mode-dependent DAC mismatch, and a mode-dependent ramp mismatch other than a timing skew (`skew`) and a ramp-rate difference (`kmode`), such as a mode-dependent start level. Comparator offset and noise: `cmp`.

`lms` has the unfolded counterpart of the duty term: with **`dcpre` = 1** the duty correction is applied to the error before the polynomial, q′ = q + gdc·(h − ½), and the code is g1·q′ + g2·(q′² − E[q′²]) + g3·(…) (gdc in oscillator periods, settling at duty − 0.5). With a bent ramp the falling-edge shift multiplies the local slope, which leaves a cross term (duty − 0.5)·q·h that the code d = … + gdc·h cannot cancel; inside the polynomial's argument the q² term carries it. `dcpre` = 0 (default) is bit-identical to the block before it. With `dcpre` = 0, **`dcc` = 1** centres the duty term outside the polynomial, d = … + gdc·(h − ½): the uncentred gdc·h carries gdc/2 on every cycle, so the noise of gdc (the sign-LMS keeps it moving) is applied directly as a phase offset. `dcc` = 0 (default) keeps gdc·h; with `dcpre` = 1 it has no effect.

```bash
python3 tests/test_fold.py                 # fold_spd, pswap, fold_lms open and closed loop, vdac comp, lms dcpre and dcc, linear model (~6 min)
python3 tests/test_cmp.py                  # cmp, fold_lms centred, epost and per-mode terms (gm offset, fold_spd kmode; open and closed loop), linear model with cmp (~2.5 min)
```

## DTC range reduction, duty cycle and the extended LMS

A DTC that cancels a MASH 1-1 error must span two oscillator periods. If the divider can also stop on the
oscillator's **falling** edge, it counts half periods, and the error (and the DTC range, noise and INL) halves.
The falling edge brings a new error: an oscillator whose duty cycle is not exactly 50 % puts it
(duty − 0.5)·T away from mid-period. The blocks model all three parts, and the LMS calibrates them together.

| Block | What was added | Default (unchanged behaviour) |
|---|---|---|
| `dsm` | `half = 1`: the MASH runs on 2·N̄ and `N` becomes the **end phase** of each count (an integer stops on a rising edge, a half-integer on a falling edge, measured from the rising edge the count started in). `qacc`/`qnext` stay in oscillator periods, with half the range | `half = 0` |
| `vco`, `dco` | `duty`: the fraction of each period the output is high. The clock wire is now `(T, jitter, duty)` | `duty = 0.5` |
| `divider` | half-period counting with the oscillator's duty (the falling edge is `duty·T` after the rising edge; jitter accumulates over partial periods), and a registered output `h` = 1 when the edge it hands the PD is a falling edge | integer `N` counts exactly as before |
| `lf_vco` | `duty` for half-integer `N`, and an output `h` (same cycle, like `t`) | `duty = 0.5` |
| `lms` | the code is `d = g1·q + g2·(q² − E[q²]) + g3·(q³ − E[q⁴]/E[q²]·q) + gdc·h`, each coefficient learned with its own step (`mu1`, `mu2`, `mu3`, `mudc`). `E[·]` are running means over the actual codes, so the terms stay decorrelated whatever the code range. `gdc` settles at (duty − 0.5)·g1. `dcpre = 1` applies the duty term before the polynomial; `dcc = 1` centres it outside, `gdc·(h − ½)` (see **Sign-folded sampler**) | `mu2 = mu3 = mudc = 0`, `dcpre = dcc = 0`: the thesis gain-only LMS, bit-identical |

**Wiring.** Registered divider (DPLL or `vco` + `divider`): `dsm.qacc → lms.qacc`, `divider.h → lms.h`.
`lf_vco`: `dsm.qnext → lms.qacc`, `lf_vco.h → lms.h`. The DTC needs the halved code range plus headroom for the
`gdc` and INL terms: with `gain = Tvco/fsr`, `offset = 0.5` and `fsr ≈ 1.25·Tvco` the code stays in range. In a
linear-PD loop, a BBPD in parallel with the sampler gives the LMS its sign.

**Checks** (`python3 tests/test_range_reduction.py`, about 20 s):

| Check | Result |
|---|---|
| `dsm` half mode against the validation fixture `validation/blocks/dsm_half.py` | identical N and qnext over 60 000 cycles; counts average to N̄; error span 1.00 vs 1.99 periods ordinary |
| Open loop, noise off, both loop styles, duty 0.5 | PD error flat to 0.01 fs |
| Duty 0.47, no correction | two levels −4618.937 fs apart (expected (D − 0.5)·T = −4618.937 fs), the late one exactly on the h = 1 cycles |
| Duty 0.47, `gdc` preset to −0.03 | flat again (0.04 fs) |
| `examples/bbpd_dpll_rr.json`, LMS from g2 = g3 = gdc = 0 | g1 1.0343, g2 +0.0180, g3 −0.0138, gdc −0.0310 vs (D − 0.5)·g1 = −0.0310; no drift |
| Open-loop DTC residual with the final coefficients | 30 fs rms vs 2311 fs with gain only; INL part alone 8.8 vs 133 fs |
| Closed-loop jitter | 92 fs with full calibration vs 1303 fs with gain only |
| `lf_vco` sampling PLL, range reduction, duty 0.47 | gdc −0.03004 vs −0.03000; jitter 111 fs vs 428 fs without the duty term |

`python3 tests/fingerprint.py` reruns every example and five option variants (half-integer `lf_vco`, DSM
orders 1 and 3, cubic INL, pulsed loop filter), plus the sign-folded loop of `tests/test_fold.py` as it is and
with `fold_lms` `centred` and `epost` and a `cmp` after `pswap`, and with a gm offset and the per-mode terms, and compares a hash of every signal, time wire
and oscillator edge with a recorded baseline: all blocks give bit-identical results with their defaults.

Results that pass through the platform's numerical libraries can differ in the last bits between platforms: the
linear-algebra library behind the filter matrices of `loop_filter` and `lf_vco` (shown for the matrix exponential), and
possibly the C maths library (`exp` and `expm1` in `fold_spd`; not shown). Each platform therefore has its own baseline,
`tests/fingerprint_baseline.<system>-<machine>.json`. The exit status says what was found:

| Exit status | Meaning |
|---|---|
| 0 | every hash matches |
| 1 | at least one hash differs from this platform's own baseline: the results of the code changed |
| 2 | there is no baseline for this platform, and at least one hash differs from the reference `tests/fingerprint_baseline.json` |

After status 2, run the other tests, and if they pass record a baseline with `python3 tests/fingerprint.py --save`.
It writes only this platform's file, with the versions used, the commit, and the outputs that differ from the
reference. After an upgrade of numpy, scipy or Python the last bits can change as well; the comparison then names the
versions that differ from the recorded ones. `python3 tests/test_fingerprint_baseline.py` checks the choice of the file (about a second).
