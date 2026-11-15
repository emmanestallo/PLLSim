# PLLSim

A Python port of the thesis cycle-by-cycle time-domain PLL model (`../mainLoop.m`), split into blocks you wire together and edit in a VS Code Dark Modern GUI.

```bash
python3 -m pip install --user -r requirements.txt
python3 pllsim_gui.py                          # opens examples/bbpd_dpll.json
python3 pllsim_gui.py examples/spd_pll.json
python3 -m pllsim examples/bbpd_dpll.json      # no GUI: prints the jitter
```

## What is in it

| Example | Blocks |
|---|---|
| `examples/bbpd_dpll.json` | the thesis model: Reference → DTC → BBPD → DLF (gear shifting) → DCO → ÷N divider, MASH 1-1 DSM driving N, split-path DTCs with sign-LMS gain calibration |
| `examples/spd_pll.json` | sampling PD → gm stage → type-II loop filter (R, C1, C2) → VCO → ÷N divider |

The oscillator is set by its gain only: **DCO** `f = f0 + kdco·code` (Hz/LSB), **VCO** `f = f0 + kvco·(v − v0)` (Hz/V). The coarse/fine tuning-curve model of `DCOBlock.m` is gone. The oscillator sends a **clock** wire (its period and period jitter) to the **divider**, which counts N periods and outputs the divider edge.

The port was checked against the MATLAB model. Both ran 1.3 M cycles with the LMS turned on at cycle 10⁶:

| | MATLAB | Python |
|---|---|---|
| Jitter, 10 kHz – 100 MHz | 86.0 fs | 86.5 fs |
| LMS gain g1 | 0.8156 | 0.8159 (ideal Tdco/FSR = 0.8160) |
| L(f) at 100 kHz / 1 MHz / 10 MHz | −119.3 / −118.0 / −131.5 | −119.8 / −118.4 / −131.4 dBc/Hz |
| Run time | ~10 s | 5 s |

The only expected difference is the locked DLF code: −52838 in MATLAB and −52431 in Python. The MATLAB DCO is linear in period and the Python one is linear in frequency.

## Using the GUI

- **Blocks:** double-click a block type in the library, or drag it onto the diagram. Select a block to edit its parameters in PROPERTIES. Values take SPICE notation (`190p`, `6.5g`, `100meg`, `2**-12`).
- **Code:** **double-click a block**, or click the **{ }** in its header, to open its code in a tab. **Ctrl+S** saves the file and reloads the block, and every block of that type picks up the change. F5 also saves open code tabs before it runs. Errors show in OUTPUT and the line is highlighted.
- **Wires:** drag from a pin to a pin. An input has one driver; Delete removes the selection.
- **Plots:** after a run (F5), **click a wire or an output pin** to plot it. Ctrl+click adds another trace. The SIGNALS panel has two views:
  - **Waveform:** digital and voltage signals vs time. Digital values are shown as value / full scale (each port declares its full scale, e.g. the DLF code is divided by 2^(bits−1)).
  - **Spectrum:** the same signals over the last `pn_cycles` cycles. Digital wires are in dBFS/Hz (value / full scale) and voltage wires in dBV/Hz (dB re 1 V²/Hz). **Time wires** (reference, DTC and divider edges) show their **phase noise** L(f) in dBc/Hz at fref, with the rms jitter in the legend. A divider edge reads 20·log₁₀N below the oscillator in band. Clicking a time wire switches to this view.
  - Current and clock wires cannot be plotted.
- **Phase noise:** after a run, the PHASE NOISE tab shows L(f) and the rms jitter at the oscillator output. The method follows `PN_dBc.m`; the divider keeps the oscillator edges of the last `pn_cycles` reference cycles, so the curve is labeled with the divider's id. Every FFT bin is drawn, so spurs keep their height. The title shows the resolution (about fosc / (pn_cycles·N/4.5)), and a spur closer in than a few resolution bins can't be seen, so raise `pn_cycles` to see it. Spurs read in dBc/Hz: add 10·log10(1.5 × resolution) to get dBc (Hann window; see `WINDOW` in `pllsim/analysis.py`).
  - **Overlay a node:** with the PHASE NOISE tab open, click a time wire (e.g. `ref.t`) to draw its phase noise referred to the output (+20·log₁₀N). Ctrl+click adds more.
  - **Contributions:** re-runs the diagram once per noise source with the others off, plus once with no random noise. The last run is the deterministic part: ΔΣ, DTC and DLF quantization, and the bang-bang limit cycle. Each run is drawn on top of the total. They add up exactly only in a linear loop; in a bang-bang loop the BBPD gain depends on the jitter, and the no-noise run limit-cycles.
  - **Smooth** averages every curve in log-spaced bins to make them easier to compare; it flattens spurs.
- Keys: F5 run, Shift+F5 stop, Ctrl+S save, Ctrl+O open, Ctrl+Shift+N new block type, Ctrl+B side bar, Ctrl+J panel, Ctrl+0 fit diagram. Wheel zooms; dragging the background pans.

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
- **Kinds:** `"time"` carries absolute edge times in seconds, `"digital"` a number, `"voltage"` volts, `"current"` amperes, and `"clock"` an oscillator's `(period, rms period jitter)` in seconds.
- **Optional extras** in the same file:

  | Line | Meaning |
  |---|---|
  | `defaults = {"N": 43}` | value of an input when nothing is wired to it (otherwise 0) |
  | `fullscale = {"code": 2**19}` | full scale of a digital output in plots (a number, or a function of `b` like `lambda b: 2 ** (b.bits - 1)`); default 1 |
  | `delayed = ["e"]` | these inputs read last cycle's value (LMS error) |
  | `registered = ["div"]` | every reader sees this output one cycle later (oscillators: the PD reads the divider edge on the next cycle) |
  | `noise = {"jitter": 0}` | noise-source parameters and the value that turns each off (used by Contributions) |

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
- **Oscillator noise:** the divider adds the period jitter of each of the N periods. When edges are not stored they are added as one draw, √N·σ, which has the same statistics. In the last `pn_cycles` cycles every edge is generated, so the phase noise reaches past fref/2.
- **DSM:** MASH 1-1-1, order 0 to 3. `qacc` is the accumulated error of the N values already applied, so the DTC at cycle k cancels the divider edge that arrives at cycle k. This is the same alignment as `qerr_acc(k-1)` in `mainLoop.m`.
- **Loop filter:** the gm current flows for the first `duty` fraction of each cycle. Each cycle is integrated exactly (matrix exponential) in `steps` sub-steps, and the VCO gets the cycle-average control voltage.
- **Sampling PD:** samples a sine reference, `v = vcm + amp·sin(2π fref (t_div − t_ref))`, plus kT/C noise.
