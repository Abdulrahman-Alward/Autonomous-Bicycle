"""#87: does p9/sysid.py recover the COMMAND DELAY (and the wheel time constant) when the true delay is not 1 step?

The first validation (scripts/p9_sysid_validate.py, 2026-12-12) used a true delay of 1 control step only. This check
repeats the identification on simulator logs with known truth for true delays 0, 1, 2, 3, 4 and 5 steps (5 lies outside
the identification grid DELAYS = 0..4, to show what happens then), with the same realistic sensor/actuator model
(IMU noise 0.2 deg, gyro noise 0.03 rad/s, IMU lag up to 20 ms, gyro lag up to 5 ms, deadband up to 0.08, actuator lag
up to 5 ms), a 1 deg zero error, 4 truths (nominal P9 estimate, handoff stand-in, 2 draws from the training
distribution), the P9-fit v0 policy without and with 0.10 exploration noise, and alpha fixed from 10 motor-off
releases (the recommended use).

Writes p9/evidence/simulation/delay_validation.{json,md}. SIMULATION ONLY: it bounds the method when the model structure
is right; it is not a statement about the real P9.

    python scripts/p9_delay_validate.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

RL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL))

from p9 import sysid  # noqa: E402
from p9.robot_sim import SimIO  # noqa: E402

sys.path.insert(0, str(RL / "scripts"))
from p9_sysid_validate import Dither, realistic  # noqa: E402

TRUE_DELAYS = (0, 1, 2, 3, 4, 5)
LOG_SEEDS = (50, 51, 52, 53)          # SimIO seeds (episode seeds 7,500,001-7,530,001; P9 robot-simulator range)
RELEASE_SEEDS = tuple(range(60, 70))  # differ from the 2026-12-12 validation (logs 20-23, releases 40-49)
SIM_MAX_DELAY = 3                     # P9Env's command history; longer delays are made by delayed_log


def overrides(delay):
    o = realistic()
    d = min(int(delay), SIM_MAX_DELAY)
    o["actuator"].update(delay_steps=d, delay_steps_max=d)
    return o


def delayed_log(truth, seconds, seed, policy, delay, name):
    """Like sysid.synthetic_log, for true delays above the simulator's maximum (P9Env keeps a 3-command history and
    refuses longer actuator delays): the logged command is held for delay - 3 extra steps before it is driven, so the
    plant receives it exactly `delay` steps after it was logged. The policy sees its own logged commands, as on the Pi."""
    import importlib
    import math
    from collections import deque

    from p9.logs import RunLog
    from p9.robot_sim import SimIO
    _, truth_d = sysid.synthetic_log(truth, seconds=0.01, seed=seed, zero_error_deg=1.0, overrides=overrides(delay))
    core = importlib.import_module("p9").pi_module("p9_core")
    io = SimIO(truth=truth, zero_error_deg=1.0, seed=seed, per_trial_jitter_deg=0.0, overrides=overrides(delay))
    io.begin_trial(1)
    fifo = deque([0.0] * (delay - SIM_MAX_DELAY))
    hist, T, TH, THD, U = [0.0] * 3, [], [], [], []
    for k in range(int(seconds / 0.01)):
        lean, thd, _ = io.read()
        th = math.radians(lean - io.zero_true)
        if abs(math.degrees(th)) > 20.0:
            break
        a = max(-1.0, min(1.0, policy(core.observation(th, thd, hist))))
        fifo.append(a)
        io.drive(fifo.popleft())
        T.append(k * 0.01); TH.append(th); THD.append(thd); U.append(a)
        hist = [a] + hist[:-1]
        io.wait_until(0)
    log = RunLog(name, "rl_demo", np.array(T), np.array(TH), np.array(THD), np.array(U), np.array(U), np.zeros(len(T)),
                 meta={"synthetic": True, "max_duty": 1.0, "cutoff_deg": 20.0, "extra_delay_steps": delay - SIM_MAX_DELAY})
    return log, truth_d


def run(quick=False, n_boot=10, log=print):
    truths = {"nominal": None, "handoff_stand_in": SimIO(truth=str(RL / "p9/sim_truth/p9_truth_test_handoff.toml")).truth}
    if not quick:
        for s in (7, 8):
            truths[f"draw_{s}"] = SimIO(randomize_truth=True, seed=s).truth
    delays = (0, 1, 3, 5) if quick else TRUE_DELAYS
    data_kinds = (("v0_no_dither", 0.0),) if quick else (("v0_no_dither", 0.0), ("v0_dither_0.10", 0.10))
    rows = []
    for tname, truth in truths.items():
        rel = [sysid.synthetic_release(truth, seed=s, zero_error_deg=1.0, start_deg=(1.0 if i % 2 == 0 else -1.0),
                                       overrides=realistic())[0] for i, s in enumerate(RELEASE_SEEDS)]
        alpha = sysid.identify_release(rel)["estimate"]["alpha"]
        for d in delays:
            for dname, std in data_kinds:
                logs, tr = [], None
                for i, s in enumerate(LOG_SEEDS):
                    nm = f"{tname}_d{d}_{dname}_{i}"
                    if d <= SIM_MAX_DELAY:
                        lg, tr = sysid.synthetic_log(truth, seconds=20, seed=s, zero_error_deg=1.0,
                                                     policy=Dither(std, 100 + s), overrides=overrides(d), name=nm)
                    else:
                        lg, tr = delayed_log(truth, 20, s, Dither(std, 100 + s), d, nm)
                    logs.append(lg)
                secs = sum(len(x.t) for x in logs) / 100.0
                row = {"truth": tname, "true_delay": d, "data": dname, "seconds": secs}
                t0 = time.time()
                try:
                    r = sysid.identify(logs, n_boot=n_boot, alpha_fixed=alpha)
                except ValueError as e:
                    row.update(result="insufficient data", error=str(e))
                    rows.append(row)
                    log(f"{tname:17s} d={d} {dname:15s} {secs:5.1f} s of data: {e}")
                    continue
                e = r["estimate"]
                prof = r["delay_profile_rel_sse"]
                second = sorted(v for k, v in prof.items() if k != e["d"])[0] if len(prof) > 1 else None
                row.update(result="identified", d_hat=int(e["d"]), correct=int(e["d"]) == d,
                           delay_profile_rel_sse={str(k): v for k, v in prof.items()}, runner_up_rel_sse=second,
                           delay_flag_identifiable=bool(r["identifiable"]["delay"]), at_grid_edge=int(e["d"]) == max(sysid.DELAYS),
                           tau_rel_error=(e["tau"] - tr["tau"]) / tr["tau"], beta_rel_error=(e["beta"] - tr["beta"]) / tr["beta"],
                           r2=r["r2"], excitation=r["excitation_share"], runtime_s=time.time() - t0)
                rows.append(row)
                log(f"{tname:17s} d={d} {dname:15s} {secs:5.1f} s -> d_hat {e['d']} ({'ok' if row['correct'] else 'WRONG'}), "
                    f"runner-up SSE x{second:.3f}, tau {100 * row['tau_rel_error']:+.0f} %, beta {100 * row['beta_rel_error']:+.0f} %")
    rep = tau_repeatability(truths, quick, log)
    out = {"rows": rows, "summary": summarize(rows), "grid": list(sysid.DELAYS), "tau_repeatability": rep}
    out["fit_quality"] = fit_quality(out)
    return dict(out, **{
            "conditions": {"sensors": realistic()["sensors"], "actuator": "realistic() with delay_steps = delay_steps_max = true delay (above 3: 3 in the actuator plus a command FIFO)",
                           "zero_error_deg": 1.0, "logs": f"{len(LOG_SEEDS)} x up to 20 s per case (falls end early)",
                           "releases": "10 x from +-1 deg, motor off; alpha fixed from them", "n_boot": n_boot}})


# Balancing-log seed sets for the repeatability check at a true delay of 1 (SimIO seeds must be < 100). Set 20-23 is the
# one used by the 2026-12-12 validation; 50-53 is the one used above.
REPEAT_SETS = ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15), (16, 17, 18, 19), (20, 21, 22, 23),
               (50, 51, 52, 53), (80, 81, 82, 83), (84, 85, 86, 87), (88, 89, 90, 91))


def tau_repeatability(truths, quick=False, log=print):
    """How much the identified wheel time constant (motor response) and beta vary with the particular balancing logs:
    same truth, same conditions, true delay 1, alpha from the same 10 releases, 10 different sets of 4 logs."""
    sets = REPEAT_SETS[:3] if quick else REPEAT_SETS
    out = {}
    for tname, truth in truths.items():
        rel = [sysid.synthetic_release(truth, seed=s, zero_error_deg=1.0, start_deg=(1.0 if i % 2 == 0 else -1.0),
                                       overrides=realistic())[0] for i, s in enumerate(RELEASE_SEEDS)]
        alpha = sysid.identify_release(rel)["estimate"]["alpha"]
        rows = []
        for ss in sets:
            logs, tr = [], None
            for s in ss:
                lg, tr = sysid.synthetic_log(truth, seconds=20, seed=s, zero_error_deg=1.0, policy=Dither(0.0, s),
                                             overrides=overrides(1), name=f"{tname}_rep_{s}")
                logs.append(lg)
            r = sysid.identify(logs, n_boot=2, alpha_fixed=alpha)    # point estimate does not depend on n_boot
            e = r["estimate"]
            rows.append({"log_seeds": list(ss), "seconds": sum(len(x.t) for x in logs) / 100.0, "d_hat": int(e["d"]),
                         "tau_rel_error": (e["tau"] - tr["tau"]) / tr["tau"], "beta_rel_error": (e["beta"] - tr["beta"]) / tr["beta"],
                         "sat_rel_error": (e["sat"] - tr["sat"]) / tr["sat"], "excitation": r["excitation_share"], "r2": r["r2"]})
            log(f"repeat {tname:17s} logs {ss[0]}-{ss[-1]}: tau {100 * rows[-1]['tau_rel_error']:+.0f} %, "
                f"beta {100 * rows[-1]['beta_rel_error']:+.0f} %, d {e['d']}")
        te = np.array([x["tau_rel_error"] for x in rows])
        be = np.array([x["beta_rel_error"] for x in rows])
        out[tname] = {"rows": rows, "tau_rel_error": {"median": float(np.median(te)), "min": float(te.min()), "max": float(te.max()),
                                                      "max_abs": float(np.abs(te).max())},
                      "beta_rel_error": {"median": float(np.median(be)), "min": float(be.min()), "max": float(be.max()),
                                         "max_abs": float(np.abs(be).max())},
                      "delay_correct": sum(x["d_hat"] == 1 for x in rows), "sets": len(rows)}
    return out


R2_OK = 0.5


def fit_quality(res):
    pts = [(r["r2"], abs(r["tau_rel_error"])) for r in res["rows"]
           if r.get("result") == "identified" and r["true_delay"] <= max(res["grid"])]
    for x in (res.get("tau_repeatability") or {}).values():
        pts += [(r["r2"], abs(r["tau_rel_error"])) for r in x["rows"]]
    if not pts:
        return None
    ok = [e for r2, e in pts if r2 >= R2_OK]
    low = [e for r2, e in pts if r2 < R2_OK]
    return {"r2_threshold": R2_OK, "ok": {"cases": len(ok), "max_abs_tau": max(ok, default=float("nan"))},
            "low": {"cases": len(low), "max_abs_tau": max(low, default=float("nan"))}}


def summarize(rows):
    out = {}
    for d in sorted({r["true_delay"] for r in rows}):
        sel = [r for r in rows if r["true_delay"] == d]
        ok = [r for r in sel if r.get("result") == "identified"]
        out[str(d)] = {"cases": len(sel), "identified": len(ok), "insufficient_data": len(sel) - len(ok),
                       "delay_correct": sum(r["correct"] for r in ok),
                       "inside_grid": d <= max(sysid.DELAYS),
                       "tau_max_abs_rel_error": max((abs(r["tau_rel_error"]) for r in ok), default=None),
                       "beta_max_abs_rel_error": max((abs(r["beta_rel_error"]) for r in ok), default=None),
                       "min_runner_up_rel_sse": min((r["runner_up_rel_sse"] for r in ok if r["runner_up_rel_sse"]), default=None),
                       "median_seconds": float(np.median([r["seconds"] for r in sel]))}
    return out


def md(res):
    L = ["# P9 delay identification across true delays (#87) - SIMULATION ONLY", "",
         "Question: does `p9/sysid.py` recover the command delay when it is not 1 step, and what happens to the wheel time "
         "constant (motor response time) then? Logs from the simulator with known truth; alpha fixed from 10 motor-off "
         "releases. These numbers bound the method when the model structure is right; they say nothing about whether the "
         "real P9 follows the model.", "",
         f"Identification grid: delays {res['grid']} control steps (10 ms each).", "",
         "| True delay (steps) | Cases | Identified | Insufficient data | Delay correct | Worst tau error | Worst beta error | "
         "Smallest runner-up SSE ratio | Median s of data |", "|---|---|---|---|---|---|---|---|---|"]
    for d, s in res["summary"].items():
        f = (lambda x: "-" if x is None else f"{100 * x:.0f} %")
        L.append(f"| {d}{'' if s['inside_grid'] else ' (outside grid)'} | {s['cases']} | {s['identified']} | "
                 f"{s['insufficient_data']} | {s['delay_correct']} / {s['identified']} | {f(s['tau_max_abs_rel_error'])} | "
                 f"{f(s['beta_max_abs_rel_error'])} | "
                 f"{'-' if s['min_runner_up_rel_sse'] is None else format(s['min_runner_up_rel_sse'], '.3f')} | "
                 f"{s['median_seconds']:.0f} |")
    L += ["", "Runner-up SSE ratio: residual sum of squares of the best other delay divided by that of the chosen one "
          "(1.0 = no preference; the method's `identifiable` flag needs > 1.02).", ""]
    if not res.get("tau_repeatability"):
        L += ["## Per case (delay sweep)", "", "| Truth | True d | Data | s | d_hat | tau error | beta error | Runner-up SSE ratio |",
              "|---|---|---|---|---|---|---|---|"]
    rep = res.get("tau_repeatability")
    fq = fit_quality(res)
    if fq:
        L += ["## Fit quality as a warning sign for tau", "",
              f"Over all identified cases inside the grid (delay sweep and repeatability sets): R2 >= {R2_OK} in "
              f"{fq['ok']['cases']} cases, worst tau error {100 * fq['ok']['max_abs_tau']:.0f} %; R2 < {R2_OK} in "
              f"{fq['low']['cases']} cases, worst tau error {100 * fq['low']['max_abs_tau']:.0f} %. "
              "An observation from four simulated truths, not a guarantee: a low R2 (here the handoff stand-in truth, weak motor "
              "and strong brush friction) means the logs hardly constrain tau, and tau should then be reported as unreliable.", ""]
    if rep:
        L += ["", "## Repeatability of the motor response time (tau) and beta - true delay 1, alpha from releases", "",
              f"Same truth and conditions, {len(next(iter(rep.values()))['rows'])} different sets of 4 balancing logs "
              "(v0 policy, no dither). This is the spread a single identification can land anywhere in.", "",
              "| Truth | Delay correct | tau error median | tau error range | beta error range |", "|---|---|---|---|---|"]
        for tname, x in rep.items():
            L.append(f"| {tname} | {x['delay_correct']} / {x['sets']} | {100 * x['tau_rel_error']['median']:+.0f} % | "
                     f"{100 * x['tau_rel_error']['min']:+.0f} to {100 * x['tau_rel_error']['max']:+.0f} % | "
                     f"{100 * x['beta_rel_error']['min']:+.0f} to {100 * x['beta_rel_error']['max']:+.0f} % |")
        L += ["", "| Truth | Log seeds | s of data | d_hat | tau error | beta error | excitation | R2 |", "|---|---|---|---|---|---|---|---|"]
        for tname, x in rep.items():
            for r in x["rows"]:
                L.append(f"| {tname} | {r['log_seeds'][0]}-{r['log_seeds'][-1]} | {r['seconds']:.0f} | {r['d_hat']} | "
                         f"{100 * r['tau_rel_error']:+.0f} % | {100 * r['beta_rel_error']:+.0f} % | {r['excitation']:.2f} | {r['r2']:.3f} |")
        L += ["", "## Per case (delay sweep)", "", "| Truth | True d | Data | s | d_hat | tau error | beta error | Runner-up SSE ratio |",
              "|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        if r.get("result") != "identified":
            L.append(f"| {r['truth']} | {r['true_delay']} | {r['data']} | {r['seconds']:.0f} | insufficient data | | | |")
            continue
        L.append(f"| {r['truth']} | {r['true_delay']} | {r['data']} | {r['seconds']:.0f} | {r['d_hat']} | "
                 f"{100 * r['tau_rel_error']:+.0f} % | {100 * r['beta_rel_error']:+.0f} % | {r['runner_up_rel_sse']:.3f} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(RL / "p9/evidence/simulation/delay_validation"))
    ap.add_argument("--report-only", action="store_true", help="rewrite the .md (and fit_quality) from the saved .json")
    a = ap.parse_args(argv)
    if a.report_only:
        res = json.loads(Path(a.out + ".json").read_text())
        res["fit_quality"] = fit_quality(res)
    else:
        res = run(a.quick)
    Path(a.out + ".json").write_text(json.dumps(res, indent=1, default=float))
    Path(a.out + ".md").write_text(md(res))
    print(md(res))


if __name__ == "__main__":
    main()
