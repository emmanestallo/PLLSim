"""Frequency divider: counts oscillator periods and outputs the time of the edge the count stops on.

What it does in the PLL
    The oscillator runs N times faster than the reference. The divider counts N oscillator periods and its
    output edge goes to the phase detector, which compares it with the reference edge. The PD reads this edge
    on the next reference cycle (the output is registered), which is the loop's one-cycle delay.

    Ordinary counting (integer N from dsm with half = 0): N whole periods, rising edge to rising edge.
    Half-period counting (dsm with half = 1, DTC range reduction): N is the end phase of the count. A
    half-integer end phase stops on the oscillator's falling edge, which comes duty * T after the rising
    edge (duty from the oscillator; 0.5 is an ideal 50 % clock). The next count then starts from that falling
    edge. Any duty error shifts every falling-edge stop by (duty - 0.5) * T; the h output flags those cycles
    so the LMS can correct the shift through the DTC (lms.py, gdc).

Inputs
    clk     oscillator clock wire: (T, jitter) or (T, jitter, duty), where T is the oscillator period this
            cycle (s), jitter the rms period jitter per oscillator cycle (s, white FM) and duty the fraction
            of the period the oscillator output is high (0.5 when the oscillator does not give one).
    N       division ratio (an integer), or the end phase from dsm in half mode (a half-integer is allowed).

Outputs (registered: the PD reads them on the next reference cycle)
    div     time of the divider edge (s).
    h       1 if that edge is an oscillator falling edge (half-period counting), 0 if a rising edge.

State kept between cycles
    t       time of the last divider edge (s).
    start   where the current count starts within the oscillator period, in periods: 0.0 after a rising
            edge, duty after a falling edge.
    noise   one standard-normal draw per reference cycle, for the jitter accumulated over a count.
    edges   every oscillator rising edge of the last pn_cycles reference cycles, for the phase-noise plot.

Per-cycle variables in step()
    whole   whole periods to the end phase (floor(N)).
    falling True when the count stops on a falling edge (N has a half).
    stop    end phase in periods, from the rising edge the count started in: whole (+ duty if falling).
    span    periods between the previous divider edge and this one: stop - start.
    seg     duration of each piece of the count in periods (first piece shorter after a falling edge).

Jitter: the oscillator's phase diffuses, so a count of span periods adds jitter * sqrt(span) of timing
error (each period adds an independent jitter; a falling-edge piece adds jitter * sqrt(its length)).
"""
import math
import numpy as np

inputs = {"clk": "clock", "N": "digital"}
outputs = {"div": "time", "h": "digital"}
params = {}
defaults = {"N": 43}
registered = ["div", "h"]  # the PD reads this edge (and its flag) on the next cycle


def reset(b):
    b.t = 0.0             # time of the last divider edge
    b.start = 0.0         # the first count starts on a rising edge
    b.edges = []
    b.noise = b.sim.rng.standard_normal(b.sim.n).tolist()


def step(b, clk, N):
    T, jitter = clk[0], clk[1]
    duty = clk[2] if len(clk) > 2 else 0.5
    k = b.sim.k
    keep_edges = k >= b.sim.n - b.sim.pn_cycles      # last pn_cycles cycles: record every oscillator edge

    whole = math.floor(N)
    falling = (N - whole) > 0.25                     # a half-integer end phase stops on the falling edge

    if not falling and b.start == 0.0:
        # ordinary count: N whole periods, rising edge to rising edge
        N = int(N)
        if not keep_edges:                           # only the N-th edge is needed
            b.t += N * T + jitter * math.sqrt(N) * b.noise[k]
        else:                                        # keep every edge for the phase-noise plot
            e = b.t + np.cumsum(T + jitter * b.sim.rng.standard_normal(N))
            b.edges.append(e)
            b.t = float(e[-1])
        return b.t, 0

    # half-period count: may start on a falling edge, may stop on one
    stop = whole + (duty if falling else 0.0)        # end phase, in periods from the start period's rising edge
    span = stop - b.start                            # periods between the previous divider edge and this one
    if not keep_edges:
        b.t += span * T + jitter * math.sqrt(span) * b.noise[k]
    else:
        seg = np.ones(whole)                         # rising edges at phases 1 .. whole
        seg[0] = 1.0 - b.start                       # the first one is closer after a falling-edge start
        rising = b.t + np.cumsum(seg * T + jitter * np.sqrt(seg) * b.sim.rng.standard_normal(whole))
        b.edges.append(rising)
        b.t = float(rising[-1])
        if falling:                                  # then on to the falling edge, duty * T later
            b.t += duty * T + jitter * math.sqrt(duty) * b.sim.rng.standard_normal()
    b.start = duty if falling else 0.0               # where the next count starts
    return b.t, 1 if falling else 0
