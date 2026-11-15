"""Exact continuous-time propagation of a current-driven RC loop filter and a linear VCO's phase.

The filter is solved by nodal analysis (capacitor-less nodes are eliminated), and its state is
kept in modal coordinates y, with A = V diag(lam) V^-1. RC networks have real eigenvalues <= 0.
Over a stretch of length s with a constant input current u:

    y(s)          = e^(lam s) y + phi1(lam, s) b u
    integral of y = phi1(lam, s) y + phi2(lam, s) b u
    v             = w . y + d u

where phi1 = (e^(lam s) - 1) / lam and phi2 = (phi1 - s) / lam (s and s^2/2 when lam = 0).
The VCO, f = f0 + kvco (v - v0), has phase theta(s) = theta0 + a s + kvco * (integral of v)
in cycles, with a = f0 - kvco v0.

An interval starts at a sampling instant. The current u flows for tp seconds (tp <= 0: the
whole interval), and then the filter runs free.
"""
import math

import numpy as np


def _phi12(lam, s):
    if lam == 0.0:
        return s, 0.5 * s * s
    x = lam * s
    if abs(x) < 1e-3:
        return (s * (1 + x / 2 + x * x / 6 + x ** 3 / 24 + x ** 4 / 120),
                s * s * (0.5 + x / 6 + x * x / 24 + x ** 3 / 120 + x ** 4 / 720))
    p1 = math.expm1(x) / lam
    return p1, (p1 - s) / lam


def _phi12v(lam, s):
    if lam == 0.0:
        return s, 0.5 * s * s
    x = lam * s
    p1 = np.expm1(x) / lam
    p2 = (p1 - s) / lam
    small = np.abs(x) < 1e-3
    if small.any():
        xs, ss = x[small], s[small]
        p1[small] = ss * (1 + xs / 2 + xs * xs / 6 + xs ** 3 / 24 + xs ** 4 / 120)
        p2[small] = ss * ss * (0.5 + xs / 6 + xs * xs / 24 + xs ** 3 / 120 + xs ** 4 / 720)
    return p1, p2


def rc_state_space(r, c1, c2, r3=0.0, c3=0.0, rp=0.0):
    """(A, B, c, d) of the loop filter: dx/dt = A x + B u, v = c x + d u, x = capacitor voltages.

    Nodes: 0 = input (C2, optional shunt rp), 1 = R-C1 junction (if c1 > 0), 2 = VCO node behind
    R3 with C3 (if r3 > 0). The VCO reads node 2 if it exists, otherwise node 0.
    """
    caps, names = [c2], ["in"]
    if c1 > 0:
        if r <= 0:
            raise ValueError("c1 > 0 needs r > 0")
        caps.append(c1), names.append("c1")
    if r3 > 0:
        if c3 <= 0:
            raise ValueError("r3 > 0 needs c3 > 0")
        caps.append(c3), names.append("c3")
    n = len(caps)
    Gm = np.zeros((n, n))

    def link(i, j, g):
        Gm[i, i] += g
        Gm[j, j] += g
        Gm[i, j] -= g
        Gm[j, i] -= g

    if c1 > 0:
        link(0, names.index("c1"), 1 / r)
    if r3 > 0:
        link(0, names.index("c3"), 1 / r3)
    if rp > 0:
        Gm[0, 0] += 1 / rp
    e = np.zeros(n)
    e[0] = 1.0
    out = names.index("c3") if r3 > 0 else 0
    C = np.array(caps, float)
    dyn = [i for i in range(n) if C[i] > 0]
    alg = [i for i in range(n) if C[i] <= 0]
    if alg:                                   # Kron reduction of the capacitor-less nodes
        Gaa = Gm[np.ix_(alg, alg)]
        if abs(np.linalg.det(Gaa)) == 0:
            raise ValueError("a node without capacitance has no resistive path")
        Gad, Gda, Gdd = Gm[np.ix_(alg, dyn)], Gm[np.ix_(dyn, alg)], Gm[np.ix_(dyn, dyn)]
        Ginv = np.linalg.inv(Gaa)
        Gr = Gdd - Gda @ Ginv @ Gad
        er = e[dyn] - Gda @ Ginv @ e[alg]
        if out in dyn:
            c, d = np.eye(len(dyn))[dyn.index(out)], 0.0
        else:
            row = alg.index(out)
            c, d = -(Ginv @ Gad)[row], float((Ginv @ e[alg])[row])
    else:
        Gr, er, c, d = Gm, e, np.eye(n)[out], 0.0
    Cd = C[dyn]
    return -Gr / Cd[:, None], er / Cd, np.asarray(c, float), d


class CTLoop:
    """Loop filter + VCO between two sampling instants, solved exactly (see the module docstring)."""

    def __init__(self, r, c1, c2, r3=0.0, c3=0.0, rp=0.0, f0=6.45e9, kvco=50e6, v0=0.5):
        A, B, c, d = rc_state_space(r, c1, c2, r3, c3, rp)
        lam, V = np.linalg.eig(A)
        if np.max(np.abs(lam.imag)) > 1e-9 * max(1.0, np.max(np.abs(lam))):
            raise ValueError("loop filter has complex eigenvalues")
        lam, V = lam.real, V.real
        lam[np.abs(lam) < 1e-9 * np.max(np.abs(lam))] = 0.0
        self.V, self.Vinv = V, np.linalg.inv(V)
        self.lam = [float(x) for x in lam]
        self.b = [float(x) for x in self.Vinv @ B]
        self.w = [float(x) for x in c @ V]
        self.d = float(d)
        self.nstate = len(self.lam)
        self.kv, self.a = float(kvco), float(f0) - float(kvco) * float(v0)

    def state(self, v):
        """Modal state with every capacitor at v volts (the rest state with no current, rp = 0)."""
        return [float(x) for x in self.Vinv @ np.full(self.nstate, float(v))]

    def vout(self, y, u=0.0):
        return sum(w * ym for w, ym in zip(self.w, y)) + self.d * u

    def _seg(self, y, u, s):
        y1, iv = [], self.d * u * s
        for lam, bm, wm, ym in zip(self.lam, self.b, self.w, y):
            p1, p2 = _phi12(lam, s)
            y1.append((1 + lam * p1) * ym + p1 * bm * u)
            iv += wm * (p1 * ym + p2 * bm * u)
        return y1, iv

    def run(self, y, u, tp, s):
        """(state at s, phase advance in cycles over [0, s], VCO frequency just before s)."""
        if tp <= 0 or s <= tp:
            y1, iv = self._seg(y, u, s)
            uend = u
        else:
            ya, iva = self._seg(y, u, tp)
            y1, ivb = self._seg(ya, 0.0, s - tp)
            iv, uend = iva + ivb, 0.0
        return y1, self.a * s + self.kv * iv, self.a + self.kv * self.vout(y1, uend)

    def cross(self, y, u, tp, theta0, target, s0, z=0.0, rate=0.0):
        """Time s at which theta0 + phase advance + z*sqrt(rate*s) reaches target (Newton)."""
        s = s0
        for _ in range(40):
            _, dth, f = self.run(y, u, tp, s)
            g = theta0 + dth - target
            if rate > 0:
                g += z * math.sqrt(rate * s)
                f += z * math.sqrt(rate) / (2 * math.sqrt(s))
            ds = g / f
            s -= ds
            if abs(ds) <= 1e-22 + 1e-16 * s:
                return s
        raise RuntimeError("VCO phase crossing did not converge")

    def _dtheta_vec(self, y, u, tp, s):
        def seg(y0, uu, ss):
            iv = self.d * uu * ss
            vend = np.full(ss.shape, self.d * uu)
            for lam, bm, wm, ym in zip(self.lam, self.b, self.w, y0):
                p1, p2 = _phi12v(lam, ss)
                iv = iv + wm * (p1 * ym + p2 * bm * uu)
                vend = vend + wm * ((1 + lam * p1) * ym + p1 * bm * uu)
            return iv, vend

        if tp <= 0:
            iv, v = seg(y, u, s)
        else:
            iv, v = seg(y, u, np.minimum(s, tp))
            late = s > tp
            if late.any():
                ya, iva = self._seg(y, u, tp)
                ivb, vb = seg(ya, 0.0, s[late] - tp)
                iv[late] = iva + ivb
                v[late] = vb
        return self.a * s + self.kv * iv, self.a + self.kv * v

    def edge_times(self, y, u, tp, theta0, theta1, s1, dn, rate, rng):
        """Times (from the interval start) of every VCO edge (integer phase) in (theta0, theta1].

        The VCO's white-FM phase noise over the interval is a Brownian bridge that ends at dn,
        the increment already applied at s1.
        """
        j = np.arange(math.floor(theta0) + 1, math.floor(theta1) + 1, dtype=float)
        if not len(j):
            return j
        sg = s1 * (j - theta0) / (theta1 - theta0)
        if rate > 0:
            ds = np.diff(np.concatenate(([0.0], sg)))
            W = np.cumsum(np.sqrt(rate * np.maximum(ds, 0.0)) * rng.standard_normal(len(sg)))
            Wend = W[-1] + math.sqrt(rate * max(s1 - sg[-1], 0.0)) * rng.standard_normal()
            nz = W + (sg / s1) * (dn - Wend)
        else:
            nz = np.zeros_like(sg)
        s = sg
        for _ in range(8):
            dth, f = self._dtheta_vec(y, u, tp, s)
            ds = (theta0 + dth + nz - j) / f
            s = s - ds
            if np.max(np.abs(ds)) <= 1e-22 + 1e-16 * s1:
                break
        return s
