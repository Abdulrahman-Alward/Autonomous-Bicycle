"""Validate p9/sysid.py on simulator logs with KNOWN truth, before any real log is analysed.

Matrix: truth {nominal P9 estimate, handoff stand-in truth, 2 draws from the training distribution}
      x data {v0 policy without dither (= the 2026-12-10 hardware runs), v0 + 0.10 duty exploration noise (= learner
              trials)} x {alpha free, alpha fixed from 10 motor-off releases}
with the realistic sensor/actuator model (IMU noise 0.2 deg, gyro noise 0.03 rad/s, IMU lag 20 ms, gyro lag 5 ms,
deadband up to 0.08, actuator lag 5 ms, delay 1 step) and a 1 deg zero error.
Writes p9/evidence/simulation/sysid_validation.{json,md}. These are SIMULATION results: they bound the method's error
when the model structure is right; they say nothing about whether the real P9 follows the model.

    python scripts/p9_sysid_validate.py [--quick]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

RL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL))

from p9 import V0_ACTOR, sysid  # noqa: E402
from p9.evaluate import NumpyPolicy  # noqa: E402
from p9.robot_sim import SimIO  # noqa: E402
from rwrl.config import clean_overrides  # noqa: E402

KEYS = ("alpha", "beta", "tau", "sat", "phi_c", "theta_e_deg")


class Dither:
    def __init__(self, std, seed):
        self.p, self.rng, self.std = NumpyPolicy(V0_ACTOR), np.random.default_rng(seed), std

    def __call__(self, o):
        return self.p(o) + (self.std * self.rng.standard_normal() if self.std else 0.0)


def realistic():
    o = clean_overrides()
    o["actuator"].update(delay_steps=1, delay_steps_max=1, deadband_max=0.08, lag_tau_max=0.005)
    o["sensors"].update(gyro_noise=0.03, theta_noise_deg=0.2, imu_lag_tau_max=0.02, gyro_lag_tau_max=0.005)
    return o


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 truths, fewer bootstrap draws (smoke test)")
    ap.add_argument("--out", default=str(RL / "p9/evidence/simulation/sysid_validation"))
    a = ap.parse_args(argv)
    ov = realistic()
    truths = {"nominal": None, "handoff_stand_in": SimIO(truth=str(RL / "p9/sim_truth/p9_truth_test_handoff.toml")).truth}
    if not a.quick:
        for s in (7, 8):   # draws from the TRAINING distribution (no overrides: clean_overrides switches randomisation off)
            truths[f"draw_{s}"] = SimIO(randomize_truth=True, seed=s).truth
    n_boot = 10 if a.quick else 30
    rows = []
    for tname, truth in truths.items():
        rel = [sysid.synthetic_release(truth, seed=40 + i, zero_error_deg=1.0, start_deg=(1.0 if i % 2 == 0 else -1.0),
                                       overrides=ov)[0] for i in range(10)]
        R = sysid.identify_release(rel)
        for dname, std in (("v0_no_dither", 0.0), ("v0_dither_0.10", 0.10)):
            logs, tr = [], None
            for s in range(4):
                lg, tr = sysid.synthetic_log(truth, seconds=20, seed=20 + s, zero_error_deg=1.0, policy=Dither(std, s),
                                             overrides=ov, name=f"{tname}_{dname}_{s}")
                logs.append(lg)
            secs = sum(len(lg.t) for lg in logs) / 100.0
            rows.append({"truth": tname, "data": "release_x10", "alpha_mode": "-", "seconds": float(sum(len(x.t) for x in rel) / 100),
                         "est": {"alpha": R["estimate"]["alpha"], "theta_e_deg": R["estimate"]["theta_e_deg"]},
                         "ci95": R["ci95"], "truth_values": {k: tr[k] for k in KEYS}})
            for amode, af in (("free", None), ("release", R["estimate"]["alpha"])):
                t0 = time.time()
                r = sysid.identify(logs, n_boot=n_boot, alpha_fixed=af)
                rows.append({"truth": tname, "data": dname, "alpha_mode": amode, "seconds": secs, "r2": r["r2"],
                             "excitation": r["excitation_share"], "d": r["estimate"]["d"],
                             "est": {k: r["estimate"][k] for k in KEYS}, "ci95": {k: r["ci95"][k] for k in KEYS},
                             "truth_values": {k: tr[k] for k in KEYS}, "outside_own_ci": r["estimate_outside_own_ci"],
                             "runtime_s": time.time() - t0})
                print(f"{tname:17s} {dname:15s} alpha {amode:7s} " + " ".join(
                    f"{k} {_err(r['estimate'][k], tr[k], k)}" for k in KEYS), flush=True)
    # de-duplicate the release rows (one per truth)
    seen, out_rows = set(), []
    for row in rows:
        key = (row["truth"], row["data"], row["alpha_mode"])
        if key not in seen:
            seen.add(key)
            out_rows.append(row)
    summary = _summary(out_rows)
    Path(a.out + ".json").write_text(json.dumps({"rows": out_rows, "summary": summary, "conditions": {
        "sensors": ov["sensors"], "actuator": ov["actuator"], "zero_error_deg": 1.0, "logs": "4 x up to 20 s (falls end early)",
        "releases": "10 x from +-1 deg, motor off, stop at 15 deg"}}, indent=1, default=float))
    Path(a.out + ".md").write_text(_md(out_rows, summary))
    print(json.dumps(summary, indent=1))


def _err(e, t, k):
    return f"{e - t:+.2f}deg" if k == "theta_e_deg" else f"{100 * (e - t) / t:+.0f}%"


def _summary(rows):
    out = {}
    for data in ("v0_no_dither", "v0_dither_0.10"):
        for am in ("free", "release"):
            sel = [r for r in rows if r["data"] == data and r["alpha_mode"] == am]
            if not sel:
                continue
            d = {}
            for k in KEYS:
                errs = [(r["est"][k] - r["truth_values"][k]) if k == "theta_e_deg" else
                        abs(r["est"][k] - r["truth_values"][k]) / abs(r["truth_values"][k]) for r in sel]
                errs = [abs(x) for x in errs]
                d[k] = {"max_abs_error": float(max(errs)), "median_abs_error": float(np.median(errs)),
                        "unit": "deg" if k == "theta_e_deg" else "relative"}
            out[f"{data}/alpha_{am}"] = d
    rel = [r for r in rows if r["data"] == "release_x10"]
    out["release_x10"] = {"alpha_max_rel_error": float(max(abs(r["est"]["alpha"] - r["truth_values"]["alpha"]) / r["truth_values"]["alpha"] for r in rel)),
                          "theta_e_max_abs_error_deg": float(max(abs(r["est"]["theta_e_deg"] - r["truth_values"]["theta_e_deg"]) for r in rel))}
    return out


def _md(rows, summary):
    L = ["# P9 system identification: validation on simulator logs with known truth", "",
         "SIMULATION ONLY. Realistic sensor/actuator model, 1 deg zero error. Errors are estimate minus truth "
         "(relative, or degrees for the balance point). These bound the method's error when the model structure is "
         "right; they are not a statement about the real P9.", "",
         "| Truth | Data | alpha | s of data | " + " | ".join(KEYS) + " |", "|---|---|---|---|" + "---|" * len(KEYS)]
    for r in rows:
        cells = []
        for k in KEYS:
            if k in r["est"]:
                cells.append(_err(r["est"][k], r["truth_values"][k], k))
            else:
                cells.append("")
        L.append(f"| {r['truth']} | {r['data']} | {r['alpha_mode']} | {r['seconds']:.0f} | " + " | ".join(cells) + " |")
    L += ["", "## Worst case over the truths", "", "| Data / alpha | " + " | ".join(KEYS) + " |", "|---|" + "---|" * len(KEYS)]
    for key, d in summary.items():
        if key == "release_x10":
            continue
        L.append(f"| {key} | " + " | ".join(
            (f"{d[k]['max_abs_error']:.2f} deg" if k == "theta_e_deg" else f"{100 * d[k]['max_abs_error']:.0f} %") for k in KEYS) + " |")
    r = summary["release_x10"]
    L += ["", f"Motor-off releases (10 per truth): alpha within {100 * r['alpha_max_rel_error']:.1f} %, balance point within "
          f"{r['theta_e_max_abs_error_deg']:.2f} deg. Systematic: a release measures alpha between m g h / a and m g h / J_B "
          "depending on how strongly bearing friction drags the wheel along (c / J_B ~ 5 % for P9).", "",
          "Bootstrap intervals from `identify()` under-cover in these checks (some exclude the truth), so the error "
          "bands in this table, not the bootstrap intervals, are the stated accuracy of the method.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
