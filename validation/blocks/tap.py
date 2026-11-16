"""Test probe: copies a time wire (e.g. bbpd.terr) onto a digital wire, so it is recorded every cycle."""

inputs = {"t": "time"}
outputs = {"x": "digital"}
params = {}


def step(b, t):
    return t
