"""
Cycle-by-cycle PLL engine.

A diagram is a set of blocks connected by wires. Once per reference cycle the engine calls
every block's step() in signal-flow order and passes the values on the wires.

A block is a plain Python file (see blocks/); its docstring is the tooltip:

    inputs  = {"ref": "time", "div": "time"}      # name: kind
    outputs = {"e": "digital", "terr": "time"}
    params  = {"sigma": 0.0}                      # become b.sigma

    def reset(b):                                 # optional, before every run
        b.count = 0

    def step(b, ref, div):                        # once per reference cycle
        return 1 if div >= ref else -1, div - ref # one value per output

`b` holds the parameters, anything the block stores on it, and b.sim (fref, tref, n,
k = this cycle, rng, pn_cycles). Optional extras in the same file:

    defaults   = {"N": 43}       values of unconnected inputs (otherwise 0)
    delayed    = ["e"]           inputs that read the previous cycle's value
    registered = ["div"]         outputs that every reader sees one cycle later
    fullscale  = {"code": 2**19} full scale of digital outputs in plots (number or
                                 function of b; default 1)
    noise      = {"jitter": 0}   noise-source parameters and the value that turns each
                                 off (used by noise contributions)

Feedback loops need one delayed input or registered output somewhere in the loop.

Kinds: "time" (absolute edge time in s), "digital", "voltage", "current", and
"clock" (an oscillator output: (period in s, rms period jitter in s[, duty cycle 0..1])).
Digital and voltage wires are recorded every cycle (waveform and spectrum plots); time
wires are recorded over the last pn_cycles cycles (phase-noise plots).
"""
import copy
import json
import inspect
import math
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TIME, DIGITAL, VOLTAGE, CURRENT, CLOCK = "time", "digital", "voltage", "current", "clock"
KINDS = (TIME, DIGITAL, VOLTAGE, CURRENT, CLOCK)
PLOTTABLE = (DIGITAL, VOLTAGE)


class Port:
    def __init__(self, name, kind, default=0.0, delay=False, registered=False, fs=1.0):
        self.name, self.kind, self.default = name, kind, default
        self.delay, self.registered, self.fs = delay, registered, fs


class BlockType:
    """What the engine and GUI need from one block file."""

    def __init__(self, path, ns):
        self.name, self.path = path.stem, path
        self.doc = (ns.get("__doc__") or "").strip()
        self.params = dict(ns.get("params", {}))
        self.noise = dict(ns.get("noise", {}))
        self.step, self.reset = ns["step"], ns.get("reset")
        dflt, fs = ns.get("defaults", {}), ns.get("fullscale", {})
        delayed, reg = set(ns.get("delayed", [])), set(ns.get("registered", []))
        self.inputs = [Port(n, k, default=dflt.get(n, 0.0), delay=n in delayed)
                       for n, k in ns.get("inputs", {}).items()]
        self.outputs = [Port(n, k, registered=n in reg, fs=fs.get(n, 1.0))
                        for n, k in ns.get("outputs", {}).items()]
        for p in self.inputs + self.outputs:
            if p.kind not in KINDS:
                raise SimError(f"{path.name}: '{p.name}' has kind '{p.kind}'; use one of {', '.join(KINDS)}")
        want = 1 + len(self.inputs)
        got = len(inspect.signature(self.step).parameters)
        if got != want:
            names = ", ".join(["b"] + [p.name for p in self.inputs])
            raise SimError(f"{path.name}: step() takes {got} arguments, expected {want}: step({names})")


class Sim:
    def __init__(self, fref=150e6, cycles=200_000, seed=1, pn_cycles=50_000, **_):
        self.fref, self.tref = float(fref), 1.0 / float(fref)
        self.n, self.k = int(cycles), 0
        self.pn_cycles = min(int(pn_cycles), self.n)
        self.seed = int(seed)                 # for blocks that need their own generator (dtc dither)
        self.rng = np.random.default_rng(self.seed)


class SimError(Exception):
    pass


# ------------------------------------------------------------------ block library
def load_block_file(path):
    """Run one block file and return its BlockType."""
    path = Path(path)
    ns = {"__name__": f"block_{path.stem}", "__file__": str(path)}
    exec(compile(path.read_text(), str(path), "exec"), ns)
    if not callable(ns.get("step")):
        raise SimError(f"{path.name}: no step(b, ...) function")
    return BlockType(path, ns)


def load_library(folder):
    """{type name: BlockType} for every .py in `folder`, plus {type name: error text}."""
    lib, errors = {}, {}
    for f in sorted(Path(folder).glob("*.py")):
        try:
            lib[f.stem] = load_block_file(f)
        except Exception:
            errors[f.stem] = traceback.format_exc(limit=-1)
    return lib, errors


# ------------------------------------------------------------------ diagram files
def load_diagram(path):
    return json.loads(Path(path).read_text())


def save_diagram(diagram, path):
    Path(path).write_text(json.dumps(diagram, indent=1))


def block_params(typ, saved, switches=False):
    """Defaults of the block type, overridden by the values saved in the diagram.

    switches=True also gives the block's internal noise switches: names in its `noise` dict that are not
    parameters. They are on (None) unless the diagram sets them to their off value, which only the
    contribution runs do (only_noise); they never show up as parameters."""
    p = dict(typ.params)
    if switches:
        p.update({k: None for k in typ.noise if k not in p})
    p.update({k: v for k, v in (saved or {}).items() if k in p})
    return p


# ------------------------------------------------------------------ run
class Result:
    def __init__(self, sim, blocks, signals, times, kinds, fs):
        self.sim, self.blocks = sim, blocks       # block id -> its b (final state)
        self.signals = signals        # "block.port" -> array, one value per cycle (digital, voltage)
        self.times = times            # "block.port" -> edge times of the last pn_cycles cycles (time)
        self.kinds = kinds            # "block.port" -> DIGITAL / VOLTAGE / TIME
        self.fs = fs                  # "block.port" -> full scale (DIGITAL)
        self.t = np.arange(sim.n) * sim.tref
        self.k0 = sim.n - len(next(iter(times.values()))) if times else sim.n - sim.pn_cycles
        # oscillator edge times kept for phase noise (blocks that have an `edges` list)
        self.edges = {bid: np.concatenate(b.edges) for bid, b in blocks.items()
                      if getattr(b, "edges", None)}

    def normalized(self, key):
        """Digital signals divided by their full scale, voltages as they are."""
        y = self.signals[key]
        return y / self.fs[key] if self.kinds[key] == DIGITAL else y

    def spectrum(self, key, fmin=0.0, fmax=np.inf):
        """(f, dB/Hz, rms) over the last pn_cycles cycles.

        time wire: phase noise L(f) in dBc/Hz at fref, rms = jitter in s
        digital:   PSD of value / full scale in dBFS/Hz, rms in full scales
        voltage:   PSD in dBV/Hz (dB re 1 V^2/Hz), rms in V
        """
        from .analysis import edge_phase_noise, signal_spectrum
        if self.kinds[key] == TIME:
            return edge_phase_noise(self.times[key], self.sim.tref, fmin, fmax)
        return signal_spectrum(self.normalized(key)[-self.sim.pn_cycles:], self.sim.fref, fmin, fmax)


def noise_sources(diagram, lib):
    """[(block id, param, off value)] for every noise source that is on in the diagram."""
    out = []
    for b in diagram["blocks"]:
        typ = lib.get(b["type"])
        if typ is not None:
            p = block_params(typ, b.get("params"), switches=True)
            out += [(b["id"], k, off) for k, off in typ.noise.items() if p.get(k) != off]
    return out


def only_noise(diagram, lib, keep=None):
    """Copy of the diagram with every noise source off except `keep` = (block id, param).

    keep=None turns all random noise off; what is left is deterministic (delta-sigma
    quantization, DTC truncation and INL, bang-bang limit cycles).
    """
    d = copy.deepcopy(diagram)
    for bid, k, off in noise_sources(diagram, lib):
        if (bid, k) != tuple(keep or ()):
            next(b for b in d["blocks"] if b["id"] == bid).setdefault("params", {})[k] = off
    return d


def _order(diagram, lib):
    """Blocks in signal-flow order. Delayed wires do not count as dependencies."""
    ids = [b["id"] for b in diagram["blocks"]]
    types = {b["id"]: lib[b["type"]] for b in diagram["blocks"]}
    deps = {i: set() for i in ids}
    for w in diagram["wires"]:
        (sb, sp), (db, dp) = w["src"], w["dst"]
        out = next(o for o in types[sb].outputs if o.name == sp)
        inp = next(i for i in types[db].inputs if i.name == dp)
        if not (out.registered or inp.delay):
            deps[db].add(sb)
    order, done = [], set()
    while len(order) < len(ids):
        ready = [i for i in ids if i not in done and deps[i] <= done]
        if not ready:
            loop = ", ".join(i for i in ids if i not in done)
            raise SimError(f"Algebraic loop through: {loop}. Mark an output registered=True "
                           "or an input delay=True somewhere in the loop.")
        order += ready
        done |= set(ready)
    return order


def check(diagram, lib):
    """Raise SimError if the diagram cannot run."""
    for b in diagram["blocks"]:
        if b["type"] not in lib:
            raise SimError(f"{b['id']}: block type '{b['type']}' is not in the library")
    bids = {b["id"]: lib[b["type"]] for b in diagram["blocks"]}
    for w in diagram["wires"]:
        (sb, sp), (db, dp) = w["src"], w["dst"]
        if sb not in bids or sp not in [o.name for o in bids[sb].outputs]:
            raise SimError(f"wire from unknown port {sb}.{sp}")
        if db not in bids or dp not in [i.name for i in bids[db].inputs]:
            raise SimError(f"wire to unknown port {db}.{dp}")
    return _order(diagram, lib)


def run(diagram, lib, progress=None, stop=None):
    """Simulate `diagram` (a dict, see load_diagram). Returns a Result.

    progress(fraction) is called every few thousand cycles; stop() returning True aborts.
    """
    order = check(diagram, lib)
    sim = Sim(**diagram.get("sim", {}))
    spec = {b["id"]: b for b in diagram["blocks"]}

    blocks, types = {}, {}
    for bid in order:
        typ = types[bid] = lib[spec[bid]["type"]]
        b = SimpleNamespace(**block_params(typ, spec[bid].get("params"), switches=True))
        b.id, b.sim = bid, sim
        try:
            if typ.reset:
                typ.reset(b)
        except Exception as e:
            raise SimError(f"{bid}.reset(): {type(e).__name__}: {e}") from e
        blocks[bid] = b

    # one slot per output port; `cur` holds this cycle, `prev` the previous one
    slot, cur = {}, []
    for bid in order:
        for o in types[bid].outputs:
            slot[(bid, o.name)] = len(cur)
            cur.append(0.0)
    prev = list(cur)

    driver = {tuple(w["dst"]): tuple(w["src"]) for w in diagram["wires"]}
    plan = []
    for bid in order:
        ins = []
        for i in types[bid].inputs:
            src = driver.get((bid, i.name))
            if src is None:
                ins.append((-1, False, i.default))
            else:
                out = next(o for o in types[src[0]].outputs if o.name == src[1])
                ins.append((slot[src], out.registered or i.delay, None))
        plan.append((bid, types[bid].step, blocks[bid], ins,
                     [slot[(bid, o.name)] for o in types[bid].outputs]))

    signals, times, kinds, fs, recs, trecs = {}, {}, {}, {}, [], []
    k0 = sim.n - sim.pn_cycles            # time wires are kept from this cycle on
    for bid in order:
        for o in types[bid].outputs:
            key = f"{bid}.{o.name}"
            if o.kind in PLOTTABLE:
                signals[key] = np.zeros(sim.n)
                kinds[key] = o.kind
                fs[key] = float(o.fs(blocks[bid]) if callable(o.fs) else o.fs)
                recs.append((signals[key], slot[(bid, o.name)]))
            elif o.kind == TIME:
                times[key] = np.zeros(sim.pn_cycles)
                kinds[key] = TIME
                trecs.append((times[key], slot[(bid, o.name)]))

    n, every = sim.n, 4096
    bid = None
    try:
        for k in range(n):
            sim.k = k
            for bid, step, b, ins, outs in plan:
                r = step(b, *[d if s < 0 else (prev[s] if p else cur[s]) for s, p, d in ins])
                if len(outs) == 1:
                    cur[outs[0]] = r
                else:
                    for s, v in zip(outs, r):
                        cur[s] = v
            for arr, s in recs:
                arr[k] = cur[s]
            if k >= k0:
                for arr, s in trecs:
                    arr[k - k0] = cur[s]
            prev[:] = cur
            if k % every == 0:
                if progress:
                    progress(k / n)
                if stop and stop():
                    sim.n = k + 1
                    for key in signals:
                        signals[key] = signals[key][:k + 1]
                    for key in times:
                        times[key] = times[key][:max(0, k + 1 - k0)]
                    break
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)[-1]
        raise SimError(f"cycle {sim.k}, block {bid}: {type(e).__name__}: {e} "
                       f"({Path(tb.filename).name}:{tb.lineno})") from e
    if progress:
        progress(1.0)
    return Result(sim, blocks, signals, times, kinds, fs)
