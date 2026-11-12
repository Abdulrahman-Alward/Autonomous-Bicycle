"""Controllability and recoverable-lean analysis for the (illustrative) prototype parameters.

Compares three bounds (assumptions in rwrl/feasibility.py) with what the LQR
and PD baselines actually achieve in the full environment (clean sensors,
nominal parameters), swept against motor current limit, initial lean rate and
control delay. Results are ILLUSTRATIVE numerical findings, not physical limits.

    .venv/bin/python scripts/feasibility.py        # -> results/feasibility/
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from rwrl import ReactionWheelBalanceEnv, clean_overrides  # noqa: E402
from rwrl.controllers import LQRController, PDController  # noqa: E402
from rwrl.evaluate import max_recoverable  # noqa: E402
from rwrl.feasibility import report  # noqa: E402
from rwrl.plots import plot_sweep  # noqa: E402
from rwrl.tuned import tuned_lqr_weights  # noqa: E402


def main():
    out = HERE / "results" / "feasibility"
    out.mkdir(parents=True, exist_ok=True)
    base = ReactionWheelBalanceEnv(overrides=clean_overrides())
    p, mode, dt = base.nominal, base.mode, base.dt
    rep = report(p, mode, dt, nominal_delay=base.cfg["actuator"]["delay_steps"])
    w = tuned_lqr_weights()
    ctrls = {"LQR (tuned)": lambda e: LQRController(e, **w), "LQR (default weights)": LQRController,
             "PD": PDController}
    for r in rep["rows"]:
        # controllers are designed on the nominal model; the episode runs with the
        # scaled current limit and the given delay
        opts = {"params": p.with_(I_max=p.I_max * r["I_max_scale"]), "delay": r["delay_steps"]}
        for name, f in ctrls.items():
            r[f"{name}_deg"] = max_recoverable(base, f(base), r["theta_dot0"], opts)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    _write_md(rep, out / "report.md", p)
    for axis, xl in (("I_max_scale", "driver current limit (x nominal)"),
                     ("theta_dot0", "initial lean rate away from upright [rad/s]"),
                     ("delay_steps", "actual control delay [steps of 10 ms] (controllers designed for 1)")):
        rows = [r for r in rep["rows"] if r["axis"] == axis]
        x = [r["value"] for r in rows]
        plot_sweep(x, {n: [r[f"{n}_deg"] for r in rows] for n in ctrls}, xl, "largest recoverable lean [deg]",
                   f"Recoverable initial lean vs {axis}", out / f"recoverable_vs_{axis}.png",
                   refs={"bang-bang reference": [r["bang_bang_deg"] for r in rows],
                         "linear bound (no delay)": [r["linear_deg (no delay)"] for r in rows]})
    print(f"written to {out}")


def _write_md(rep, path, p):
    lines = ["# Recoverable-lean analysis (ILLUSTRATIVE parameters)", "",
             f"Parameter set `{p.name}` ({p.banner}). Clean sensors, nominal parameters except the swept one.",
             "Controllers are designed on the nominal model with a 1-step delay; a run counts as recovered",
             "if the lean stays inside the limit for 5 s. Bounds are defined in `rwrl/feasibility.py`.", "",
             "Controllability: " + "; ".join(f"{m}: rank {c['rank']}, eigenvalues "
                                              f"{[round(e, 3) for e in c['eigenvalues']]}"
                                              for m, c in rep["controllability"].items()), ""]
    keys = [k for k in rep["rows"][0] if k not in ("axis",)]
    lines.append("| axis | " + " | ".join(keys) + " |")
    lines.append("|---" * (len(keys) + 1) + "|")
    for r in rep["rows"]:
        lines.append(f"| {r['axis']} | " + " | ".join(f"{r[k]:.3g}" if isinstance(r[k], float) else str(r[k])
                                                    for k in keys) + " |")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
