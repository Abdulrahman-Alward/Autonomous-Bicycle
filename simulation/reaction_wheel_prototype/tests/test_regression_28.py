"""T10: with the #28 bicycle parameters, this simulator reproduces the validated Simulink output.

Reads visualization/data/simulink/*.csv (exported from the #28 model) without
modifying anything. Same agreement criteria as visualization/compare_with_reference.py.
"""
import math
from pathlib import Path

import numpy as np
import pytest

import rwp
from conftest import check

SIMULINK = Path(__file__).resolve().parents[3] / "visualization" / "data" / "simulink"
SCENARIOS = ["D1_fall_no_control", "D2_upright_release", "D3_pulse_050ms", "D3_pulse_090ms",
             "D3_pulse_200ms", "D4_hold_torque"]


def read(name):
    path = SIMULINK / f"{name}.csv"
    if not path.exists():
        pytest.skip(f"{path} not found (export it from #28 first)")
    lines = path.read_text().splitlines()
    assert "Simulink" in lines[0], "regression oracle must be the Simulink export"
    body = [ln for ln in lines if not ln.startswith("#")]
    cols = body[0].split(",")
    data = np.loadtxt(body[1:], delimiter=",")
    return {c: data[:, i] for i, c in enumerate(cols)}


@pytest.mark.parametrize("name", SCENARIOS)
def test_T10_reproduces_simulink(bike, name):
    d = read(name)
    p = bike
    if name.startswith("D1"):
        p = p.with_(y_c=0.0)
    th0 = float(d["theta"][0])
    if name.startswith("D3"):
        dur = int(name[-5:-2]) / 1000
        cmd = rwp.Schedule.pulse(p.tau_max, dur)
    else:
        cmd = rwp.Schedule.constant(float(d["tau_cmd"][-1]))
    t_end = float(d["t"][-1])
    ts, idx = np.unique(d["t"], return_index=True)
    r = rwp.simulate(p, [th0, 0, 0, 0], cmd, t_end + 1.0, t_eval=ts)
    assert r.terminated
    tag = f"T10-{name[:2]}{name[-5:-2] if name.startswith('D3') else ''}"
    check(f"{tag}t", f"{name}: lean-limit time vs Simulink [s]", r.t[-1], 1e-6, t_end)
    t = r.t[r.t <= t_end]
    dth = math.degrees(np.max(np.abs(r.theta[:len(t)] - np.interp(t, ts, d["theta"][idx]))))
    dw = float(np.max(np.abs(r.omega[:len(t)] - np.interp(t, ts, d["omega_f"][idx]))))
    check(f"{tag}th", f"{name}: max |theta - Simulink| [deg]", dth, 5e-5)
    check(f"{tag}w", f"{name}: max |omega - Simulink| [rad/s]", dw, 5e-5)
