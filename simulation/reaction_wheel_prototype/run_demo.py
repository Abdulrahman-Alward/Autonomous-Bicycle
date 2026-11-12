"""Open-loop demonstration scenarios for the reaction-wheel prototype simulator (no controller).

    .venv/bin/python run_demo.py                     # all scenarios -> results/*.png, *.csv
    .venv/bin/python run_demo.py --show              # also open the figures
    .venv/bin/python run_demo.py --scenario P4_spinup_clamped --show
    .venv/bin/python run_demo.py --describe          # parameter table with status of every value

Every result is SIMULATION output with ILLUSTRATIVE parameters unless a
measured parameter set is given with --params. None of these scenarios uses
feedback; balancing control belongs to #52.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import rwp
from rwp.plotting import plot_trajectory

HERE = Path(__file__).resolve().parent
TH0 = math.radians(2)


def scenarios(p):
    """name -> (description, kwargs for rwp.simulate)."""
    g2 = p.mgh * math.sin(TH0)
    hold = (p.c * g2 / p.b + p.tau_c) / p.N      # holds 2 deg at t = 0 (gravity and Coulomb friction)
    s = {
        "P1_fall_no_control": (
            "No controller, released at 2 deg, zero motor torque: the body falls to the lean limit",
            dict(x0=[TH0, 0, 0, 0], command=0.0, t_end=3.0, mode="torque")),
    }
    for ms, word in ((20, "too short (falls toward +theta)"), (47, "nearly right (hovers, then falls)"),
                     (100, "too long (over-corrects, falls toward -theta)")):
        s[f"P2_pulse_{ms:03d}ms"] = (
            f"Fixed {p.tau_max:.4g} N m pulse for {ms} ms from 2 deg, no feedback: {word}",
            dict(x0=[TH0, 0, 0, 0], command=rwp.Schedule.pulse(p.tau_max, ms / 1000), t_end=5.0, mode="torque"))
    s["P3_hold_torque"] = (
        f"Constant {hold:.4g} N m that balances gravity and Coulomb friction at 2 deg at t = 0. "
        "The equilibrium is unstable and viscous friction grows with wheel speed, so open-loop "
        "torque cannot hold the lean: feedback is needed",
        dict(x0=[TH0, 0, 0, 0], command=hold, t_end=10.0, mode="torque"))
    s["P4_spinup_clamped"] = (
        "Body clamped (bench test): PWM duty 1 for 6 s (current limit, then back-EMF approach to the "
        "no-load speed), then duty 0 (driver brakes) for 3 s",
        dict(x0=[0, 0, 0, 0], command=rwp.Schedule((0.0, 6.0), (1.0, 0.0)), t_end=9.0, mode="voltage",
             clamped=True))
    return s


def run(p, name, desc, kw, out, show):
    import numpy as np
    t_end = kw["t_end"]
    r = rwp.simulate(p, kw["x0"], kw["command"], t_end, mode=kw["mode"], clamped=kw.get("clamped", False),
                     t_eval=np.linspace(0, t_end, int(t_end * 1000) + 1))
    r.to_csv(out / f"{name}.csv", name, desc)
    plot_trajectory(r, f"{name}: {desc}", out / f"{name}.png", show=show)
    end = "lean limit" if r.terminated else "end of run"
    print(f"{name:20s} {end} at t = {r.t[-1]:.3f} s, theta = {math.degrees(r.theta[-1]):+6.2f} deg, "
          f"wheel {r.omega[-1]:+8.2f} rad/s, max |current| {abs(r.current).max():.2f} A"
          f"{', saturated' if r.saturated.any() else ''}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default="illustrative_v0.toml")
    ap.add_argument("--scenario", help="run one scenario (default: all)")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--show", action="store_true", help="open the figures")
    ap.add_argument("--describe", action="store_true", help="print the parameter table and exit")
    a = ap.parse_args(argv)

    p = rwp.load(a.params)
    if p.role == "regression-only":
        ap.error(f"{p.name} is a regression-only set (#28 bicycle) and must not be presented as the prototype")
    print(p.describe() if a.describe else p.banner)
    if a.describe:
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sc = scenarios(p)
    names = [a.scenario] if a.scenario else list(sc)
    for n in names:
        if n not in sc:
            ap.error(f"unknown scenario {n!r}; choose from {', '.join(sc)}")
        run(p, n, *sc[n], out, a.show)
    print(f"Plots and CSVs in {out}")


if __name__ == "__main__":
    main()
