"""Time shift by a code difference (test fixture): t_o = t + (a - b) * period.

Stands in for the multi-phase divider and auxiliary DTC of Castoro et al., ISSCC 2023 (Fig. 4.5.2): branch
i of the multi-DTC loop sees its divider edge moved by (QE_i - QE_0) * Tdco, which is exactly the linear
part its own DTC adds on the reference side, so every BBPD works around zero time error. Ideal (after the
paper's calibration loops have converged): no noise, no quantization.
"""

inputs = {"t": "time", "a": "digital", "b": "digital"}
outputs = {"t_o": "time"}
params = {"period": 108e-12}


def step(b, t, a, c):
    return t + (a - c) * b.period
