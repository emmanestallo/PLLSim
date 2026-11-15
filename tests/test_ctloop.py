"""Check the exact propagator (pllsim/ctloop.py) against a brute-force ODE solve.

The ODE is written by hand from the circuit (KCL at each node) and solved with DOP853 at
rtol 1e-13, so it shares no code with the modal solution. Checked: VCO phase at the end of an
interval, control voltage, and the time of the N-th VCO edge, with and without a current pulse,
for the 2nd-order (C2 || R+C1), 3rd-order (+R3-C3), no-C2 and type-I (shunt rp) filters.

    python3 tests/test_ctloop.py
"""
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pllsim.ctloop import CTLoop  # noqa: E402

F0, KV, V0, T = 6.45e9, 50e6, 0.5, 1 / 150e6


def rhs_factory(p, u):
    """d/dt [v0, v1, v3, theta] from KCL; v0 is algebraic when c2 = 0."""
    r, c1, c2, r3, c3, rp = p["r"], p["c1"], p["c2"], p["r3"], p["c3"], p["rp"]

    def node0(v1, v3, v0dyn):
        if c2 > 0:
            return v0dyn
        g = (1 / r if c1 > 0 else 0) + (1 / r3 if r3 > 0 else 0) + (1 / rp if rp > 0 else 0)
        return (u + (v1 / r if c1 > 0 else 0) + (v3 / r3 if r3 > 0 else 0)) / g

    def rhs(t, x):
        v0dyn, v1, v3, th = x
        v0 = node0(v1, v3, v0dyn)
        i1 = (v0 - v1) / r if c1 > 0 else 0.0
        i3 = (v0 - v3) / r3 if r3 > 0 else 0.0
        ip = v0 / rp if rp > 0 else 0.0
        dv0 = (u - i1 - i3 - ip) / c2 if c2 > 0 else 0.0
        dv1 = i1 / c1 if c1 > 0 else 0.0
        dv3 = i3 / c3 if r3 > 0 else 0.0
        vout = v3 if r3 > 0 else v0
        return [dv0, dv1, dv3, F0 + KV * (vout - V0)]

    return rhs, node0


def ode_interval(p, x0, u, tp, s):
    """Integrate the ODE over [0, s] with the pulse on [0, tp]; returns the solutions per piece."""
    pieces, t0, x = [], 0.0, list(x0)
    for (a, b, uu) in ([(0.0, s, u)] if tp <= 0 or tp >= s else [(0.0, tp, u), (tp, s, 0.0)]):
        rhs, node0 = rhs_factory(p, uu)
        sol = solve_ivp(rhs, (a, b), x, method="DOP853", rtol=1e-13, atol=[1e-16, 1e-16, 1e-16, 1e-13],
                        dense_output=True)
        pieces.append((a, b, sol, node0))
        x = list(sol.y[:, -1])
    return pieces


def check(name, p, u, tp, dv):
    """Random initial capacitor voltages around V0, a pulse of u amps for tp, interval ~T."""
    loop = CTLoop(p["r"], p["c1"], p["c2"], p["r3"], p["c3"], p["rp"], F0, KV, V0)
    # initial capacitor voltages, in the order the module uses (in, c1, c3) restricted to capacitors
    vin, v1, v3 = V0 + dv[0], V0 + dv[1], V0 + dv[2]
    xc = [v for v, c in ((vin, p["c2"]), (v1, p["c1"]), (v3, p["c3"] if p["r3"] > 0 else 0)) if c > 0]
    y = [float(x) for x in loop.Vinv @ np.array(xc)]
    s = T * 1.003
    y1, dth, _ = loop.run(y, u, tp, s)
    pieces = ode_interval(p, [vin, v1, v3, 0.0], u, tp, s)
    th_ode = pieces[-1][2].y[3, -1]
    # control voltage at s
    a, b, sol, node0 = pieces[-1]
    xe = sol.y[:, -1]
    vout_ode = xe[2] if p["r3"] > 0 else node0(xe[1], xe[2], xe[0])
    uend = u if (tp <= 0 or s <= tp) else 0.0
    vout_mod = loop.vout(y1, uend)
    # time of the 43rd VCO edge, with the phase starting at 0
    target = 43.0
    s_mod = loop.cross(y, u, tp, 0.0, target, T)
    pieces_x = ode_interval(p, [vin, v1, v3, 0.0], u, tp, 1.2 * T)

    def th_at(t):
        for (a, b, sol, _) in pieces_x:
            if a <= t <= b:
                return sol.sol(t)[3]
        raise ValueError
    s_ode = brentq(lambda t: th_at(t) - target, 0.8 * T, 1.2 * T, xtol=1e-24, rtol=1e-15)
    # edges: all integer crossings in (0, 43] must match the ODE crossings too
    e_mod = loop.edge_times(y, u, tp, 0.0, target, s_mod, 0.0, 0.0, None)
    e_ode = np.array([brentq(lambda t, j=j: th_at(t) - j, 0.0, 1.2 * T, xtol=1e-24, rtol=1e-15)
                      for j in range(1, 44)])
    err = {"phase (cycles)": abs(dth - th_ode), "v (V)": abs(vout_mod - vout_ode),
           "N-th edge (s)": abs(s_mod - s_ode), "all edges (s)": float(np.max(np.abs(e_mod - e_ode)))}
    ok = (err["phase (cycles)"] < 1e-8 and err["v (V)"] < 1e-9 and err["N-th edge (s)"] < 1e-18
          and err["all edges (s)"] < 1e-18)
    print(f"{'PASS' if ok else 'FAIL'}  {name:38s} " + "  ".join(f"{k} {v:.1e}" for k, v in err.items()))
    return ok


def main():
    rng = np.random.default_rng(3)
    base = dict(r=1e3, c1=400e-12, c2=25e-12, r3=0.0, c3=0.0, rp=0.0)
    cases = [
        ("2nd order, current on all interval", base, 0.0),
        ("2nd order, pulse T/10", base, T / 10),
        ("3rd order (R3-C3), pulse T/4", dict(base, r3=2e3, c3=5e-12), T / 4),
        ("wide 2nd order (10k, 4.2p, 0.27p), T/10", dict(base, r=1e4, c1=4.2e-12, c2=0.27e-12), T / 10),
        ("no C2 (R + C1 only), pulse T/3", dict(base, c2=0.0), T / 3),
        ("type-I (C2 || rp, no C1), all interval", dict(base, c1=0.0, rp=5e3), 0.0),
    ]
    ok = True
    for name, p, tp in cases:
        u = 40e-6 * rng.choice([-1, 1])
        dv = rng.uniform(-0.03, 0.03, 3)
        ok &= check(name, p, u, tp, dv)
    print("all passed" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
