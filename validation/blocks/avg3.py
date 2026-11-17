"""Average of three digital inputs (test fixture): e = (a + b + c) / 3.

The 1/3 scaling after the three DTC/BBPD branches of Castoro et al., ISSCC 2023 (Fig. 4.5.1), which keeps
the phase-detector gain of three paths equal to that of one.
"""

inputs = {"a": "digital", "b": "digital", "c": "digital"}
outputs = {"e": "digital"}
params = {}


def step(b, a, bb, c):
    return (a + bb + c) / 3.0
