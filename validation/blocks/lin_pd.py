"""Linear sampling phase detector (test fixture): v = vcm + kt * (div - ref).

kt is in V per second of time error. kt = 2 pi fref amp has the same gain as spd near lock, without the
sine's curvature, so a test can isolate the loop from the PD nonlinearity.
"""
import math

inputs = {"ref": "time", "div": "time"}
outputs = {"v": "voltage"}
params = {"kt": 2 * math.pi * 150e6 * 0.5, "vcm": 0.5}


def step(b, ref, div):
    return b.vcm + b.kt * (div - ref)
