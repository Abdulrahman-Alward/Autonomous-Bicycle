"""#66 evaluation framework: P9-fit (PPO) vs P9 LQR and LQG on identical held-out scenarios, in simulation.

What #66 requires (issue text, retained in the 2026-12-13 comment): a one-time test on the same held-out scenarios in
which PPO is compared with LQR and LQG on success rate, wheel-speed drift, motor saturation, energy use and smoothness,
and shows no sustained oscillation under delay and no chatter safety stop under the nominal delay. Under the proposed
revision (awaiting team approval) the test runs in the model calibrated under #65/#88, without retraining.

This module provides the machinery and its guards. The protocol file (configs/p9_compare66_PROVISIONAL.toml) holds
every choice; its oscillation and chatter definitions and limits are PROVISIONAL until the team agrees them.

Modes (scripts/p9_compare66.py):
  tune     classical weights chosen on TUNING seeds of the model given (rule in the protocol)
  develop  machinery check on DEVELOPMENT seeds; output labelled DEVELOPMENT, never evidence for #66
  freeze   records the hashes of protocol, code, policies, model and tuned weights; refused while the protocol
           status is PROVISIONAL
  final    the one-time held-out comparison; refused unless the protocol is frozen and unchanged, the model file is
           a reviewed calibrated one ([calibration] table from a #88 analysis of real logs, never the CAD estimate),
           the protocol status is AGREED (team agreement referenced), the tuned weights were made on
           that same model, and no final output exists yet
Seeds come from ranges registered here, checked against every other registered range (never the #80 held-out range).
All results are SIMULATION results.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tomllib
from pathlib import Path

import numpy as np

from . import RL_DIR
from .classical import ActorController, P9LQG, P9LQR, P9PD
from .simenv import P9Env, env_and_p9_config, train_config

PROTOCOL_DEFAULT = RL_DIR / "configs" / "p9_compare66_PROVISIONAL.toml"
CAD_ESTIMATE = RL_DIR.parent / "reaction_wheel_prototype" / "params" / "p9_estimate_v0.toml"
CODE_FILES = ("p9/classical.py", "p9/compare66.py", "p9/simenv.py", "p9/__init__.py", "p9/pi/p9_core.py",
              "scripts/p9_compare66.py")
CODE_GLOBS = ("rwrl/**/*.py", "../reaction_wheel_prototype/rwp/**/*.py")      # simulator, metrics, rwp physics
# One fixed place per checkout for the freeze record and the final-run lock (not a path chosen per call): a second
# freeze, or a second final, is refused whatever --out is given. The lock is created BEFORE the evaluation starts.
REGISTRY_DIR = RL_DIR / "p9" / "evidence" / "compare66"
FREEZE_NAME, FINAL_LOCK_NAME = "FREEZE.json", "FINAL_STARTED.json"
# Registered seed ranges of the project (inclusive start, exclusive end). #66 uses 6,000,000-6,199,999 only.
OTHER_RANGES = {"#80 held-out": (4_000_000, 4_500_000), "P9 frozen suite p9_eval_v1": (5_000_000, 5_300_000),
                "P9 robot simulator": (7_000_000, 8_000_000), "P9 validation": (900_000, 1_000_000),
                "P9 handoff evaluation": (2_000_000, 3_300_000), "PPO v2 timing/v2.2 studies": (13_000_000, 16_000_000)}
RANGES_66 = {"tuning": (6_000_000, 6_050_000), "development": (6_050_000, 6_100_000), "heldout": (6_100_000, 6_200_000)}


class ProtocolError(RuntimeError):
    pass


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path):
    p = Path(path)
    return p if p.is_absolute() else RL_DIR / p


def load_protocol(path=PROTOCOL_DEFAULT) -> dict:
    with open(path, "rb") as fh:
        spec = tomllib.load(fh)
    for key in ("meta", "model", "conditions", "scenarios", "controllers", "tuning", "criteria"):
        if key not in spec:
            raise ProtocolError(f"protocol lacks [{key}]")
    spec["_path"] = str(Path(path).resolve())
    check_seed_plan(spec)
    return spec


# ------------------------------------------------------------------------------------------------------------- seeds
def episode_seeds(spec, stage, suite) -> list:
    """Seeds of one suite at one stage (tuning / development / heldout). Delays and controllers reuse the same seeds:
    every comparison is paired on identical episodes."""
    lo, hi = RANGES_66[stage]
    s = spec["scenarios"][suite]
    n = int(s["episodes"] if stage == "heldout" else s.get(f"episodes_{stage}", s["episodes"]))
    start = lo + int(s["seed_offset"])
    seeds = list(range(start, start + n))
    if not seeds or start < lo or seeds[-1] >= hi:
        raise ProtocolError(f"{suite}/{stage}: seeds {start}..{start + n - 1} leave the {stage} range [{lo}, {hi})")
    return seeds


def check_seed_plan(spec):
    """Suites must not overlap inside a stage, and no #66 range may touch another registered range."""
    for name, (lo, hi) in RANGES_66.items():
        for other, (a, b) in OTHER_RANGES.items():
            if lo < b and a < hi:
                raise ProtocolError(f"#66 {name} range overlaps {other}")
    for stage in RANGES_66:
        used = []
        for suite in spec["scenarios"]:
            sd = episode_seeds(spec, stage, suite)
            used.append((sd[0], sd[-1], suite))
        used.sort()
        for (a0, a1, sa), (b0, b1, sb) in zip(used, used[1:]):
            if b0 <= a1:
                raise ProtocolError(f"{stage}: suites {sa} and {sb} share seeds")


# ------------------------------------------------------------------------------------------------------------- model
def params_info(params_path) -> dict:
    """What kind of parameter file this is (the final comparison needs a calibrated one)."""
    import rwrl._rwp  # noqa: F401
    p = _rel(params_path)
    with open(p, "rb") as fh:
        doc = tomllib.load(fh)
    role = str(doc.get("meta", {}).get("role", ""))
    cal = doc.get("calibration", {})
    cad = sha256(p) == sha256(CAD_ESTIMATE)
    # rwp has no "calibrated" role or "identified" status (rwp is frozen with #80), so a calibrated file is recognised by
    # a [calibration] table (written by hand at the #88 review; there is no generator script) that points at the
    # identification it came from: analysis_file must exist, have analysis_sha256, and be a p9_analyze_logs sysid.json
    # made from HARDWARE logs only, whose reliability verdict allows every parameter taken from it
    # (_analysis_use_problems). This makes a mistaken, synthetic or over-trusted calibration evident; it cannot prove
    # the values were copied correctly from that analysis - that is what reviewed_by is for.
    problems = []
    if cad:
        problems.append("is the CAD estimate")
    if cal.get("issue") != "#88":
        problems.append("[calibration] issue is not #88")
    if cal.get("synthetic") is not False:
        problems.append("[calibration] synthetic is not false")
    if not str(cal.get("reviewed_by", "")).strip():
        problems.append("[calibration] reviewed_by is empty")
    af = cal.get("analysis_file")
    afp = _rel(af) if af else None
    if not afp or not Path(afp).exists():
        problems.append("[calibration] analysis_file missing or not found")
    elif sha256(afp) != cal.get("analysis_sha256"):
        problems.append("[calibration] analysis_sha256 does not match analysis_file")
    else:
        try:
            an = json.loads(Path(afp).read_text())
        except ValueError:
            an = {}
        an = an if isinstance(an, dict) else {}
        pv = an.get("provenance") or {}
        if not isinstance(pv, dict) or pv.get("classes") != ["HARDWARE"] or pv.get("synthetic") is not False:
            problems.append("the analysis was not made from HARDWARE logs only")
        problems += _analysis_use_problems(doc, an, cal)
    return {"path": str(p), "sha256": sha256(p), "role": role, "is_cad_estimate": cad, "calibration": cal,
            "is_calibrated": not problems, "calibration_problems": problems}


# physical value in sysid.json -> rwp parameter it may be copied into
FROM_ANALYSIS = {"J_pivot_a": "J_pivot", "K_t": "K_t", "R": "R", "I_max": "I_max", "b_w": "b_w", "tau_c": "tau_c", "b_p": "b_p"}


def _analysis_use_problems(doc, an, cal) -> list:
    """Identified values must not pass silently as validated measurements: the [calibration] table lists the parameters
    taken from the analysis (parameters_from_analysis, may be empty); none of them may be one the analysis marks
    unreliable or not identifiable, or carry the status measured/datasheet; and a parameter that equals an identified
    value (within 0.5 %) but is not listed, and is not simply the CAD estimate's value, is refused as an undeclared copy."""
    rel = an.get("reliability")
    if not isinstance(rel, dict):
        return ["the analysis has no reliability verdict (made before 2026-12-21?): re-run scripts/p9_analyze_logs.py"]
    out = []
    declared = cal.get("parameters_from_analysis")
    if not isinstance(declared, list) or not all(isinstance(x, str) for x in declared):
        return out + ["[calibration] parameters_from_analysis must list the parameters copied from the analysis "
                      "(an empty list if none)"]
    params = doc.get("params", {}) if isinstance(doc.get("params"), dict) else {}
    to_phys = {v: k for k, v in FROM_ANALYSIS.items()}
    bad = set(rel.get("unreliable_parameters") or []) | set(rel.get("not_identifiable_parameters") or [])
    why = "; ".join(rel.get("reasons") or []) or "not identifiable"
    for name in declared:
        if name not in to_phys:
            out.append(f"{name} is listed as taken from the analysis, which does not identify it")
            continue
        if to_phys[name] in bad:
            out.append(f"{name} is taken from the analysis, which marks it NOT RELIABLE ({why})")
        st = (params.get(name) or {}).get("status")
        if st in ("measured", "datasheet"):
            out.append(f"{name} is taken from the analysis but has status {st!r}: identified values are not "
                       "measurements (use 'calc' and say IDENTIFIED in its source)")
    phys = an.get("physical") or {}
    try:
        with open(CAD_ESTIMATE, "rb") as fh:
            cad = tomllib.load(fh).get("params", {})
    except OSError:
        cad = {}
    for pk, name in FROM_ANALYSIS.items():
        if name in declared:
            continue
        med = (phys.get(pk) or {}).get("median") if isinstance(phys.get(pk), dict) else None
        v = (params.get(name) or {}).get("value")
        if not (isinstance(med, (int, float)) and isinstance(v, (int, float)) and med and v):
            continue
        if v == (cad.get(name) or {}).get("value"):
            continue                                               # unchanged CAD estimate, not a copy
        if abs(v / med - 1.0) <= 0.005:
            out.append(f"{name} = {v:g} equals the identified value {med:.4g} but is not listed in "
                       "parameters_from_analysis")
    return out


def make_env(spec, delay, seconds, params_path=None) -> P9Env:
    tc = train_config(_rel(spec["model"]["base_config"]))
    cfg, _ = env_and_p9_config(tc)
    cfg = copy.deepcopy(cfg)
    c = spec["conditions"]
    pp = _rel(params_path or spec["model"]["params"])
    cfg["sim"]["params"] = str(pp)
    cfg["sim"]["episode_steps"] = int(round(seconds / cfg["sim"]["dt"]))
    cfg["actuator"].update(delay_steps=int(delay), delay_steps_max=int(delay))
    cfg["disturbance"]["push_prob"] = 0.0                     # pushes only from the scenario definition
    cfg["randomize"]["scale"] = float(c["randomize_scale"])
    cfg["sensors"]["theta_bias_max_deg"] = 0.0               # zero error comes from the scenario (options)
    return P9Env(cfg, {"obs": "v1"})                          # v1 = v0 inputs + w_hat; v0 actors read the first 5


def scenario_options(spec, suite, seed) -> dict:
    s = spec["scenarios"][suite]
    rng = np.random.default_rng([seed, 66])
    opts = {"pushes": []}
    if s.get("zero_error_max_deg"):
        opts["theta_bias"] = math.radians(float(rng.uniform(-1, 1) * s["zero_error_max_deg"]))
    if s.get("push_levels"):
        lvl = s["push_levels"][seed % len(s["push_levels"])]
        sign = 1.0 if (seed // len(s["push_levels"])) % 2 == 0 else -1.0
        opts["pushes"] = [(float(s["push_time_s"]), sign * float(lvl))]
    return opts


# ------------------------------------------------------------------------------------------------------- controllers
class _SliceObs:
    """Feed a 5-input actor the first 5 entries of the v1 observation (identical to the v0 observation)."""

    def __init__(self, ctrl, n):
        self.c, self.n, self.name = ctrl, n, ctrl.name

    def reset(self):
        self.c.reset()

    def act(self, obs):
        return self.c.act(obs[:self.n])


def build_controller(spec_c: dict, env, params=None):
    kind, name = spec_c["kind"], spec_c["name"]
    kw = {k: v for k, v in spec_c.items() if k not in ("kind", "name", "policy")}
    if kind == "ppo":
        c = ActorController(_rel(spec_c["policy"]), name=name)
        return _SliceObs(c, 2 + 3 + (1 if c.obs_version == "v1" else 0))
    if kind == "lqr":
        c = P9LQR(env, params=params, **kw)
    elif kind == "lqg":
        c = P9LQG(env, params=params, **kw)
    elif kind == "pd":
        c = P9PD(env, **kw)
    else:
        raise ProtocolError(f"unknown controller kind {kind!r}")
    c.name = name
    return c


# ------------------------------------------------------------------------------------------------------- episodes
def run_episode(env: P9Env, ctrl, seed: int, options: dict):
    """rwrl.evaluate.EpisodeResult for one episode (true state recorded for metrics only; the controller sees obs)."""
    import rwrl._rwp  # noqa: F401
    from rwp.dynamics import equilibrium_angle
    from rwrl.evaluate import EpisodeResult
    E = env.unwrapped
    obs, info = env.reset(seed=seed, options=dict(options))
    ctrl.reset()
    th_eq = equilibrium_angle(E.p)
    x0 = info["true_state"]
    t, th, w, act, app, cur, sat, rew, pe, pc = ([] for _ in range(10))
    t.append(0.0); th.append(x0[0] - th_eq); w.append(x0[3])
    te = tr = False
    while not (te or tr):
        a = ctrl.act(obs)
        obs, r, te, tr, inf = env.step(a)
        x = inf["true_state"]
        t.append(inf["t"]); th.append(x[0] - th_eq); w.append(x[3])
        act.append(inf["action"]); app.append(inf["applied"]); cur.append(inf["current"]); sat.append(inf["saturated"])
        rew.append(r); pe.append(inf["p_elec"]); pc.append(inf["p_copper"])
    A = np.array
    return EpisodeResult(getattr(ctrl, "name", "?"), seed, {}, A(t), A(th), A(th), A(w), A(act), A(app), A(cur),
                         A(sat, dtype=bool), A(rew), A(pe), A(pc), bool(te), episode=E.episode)


def episode_metrics(res, E) -> dict:
    from rwrl.evaluate import metrics
    m = metrics(res, E.dt, E.omega_scale)
    T = max(m["duration"], E.dt)
    m["final_omega_frac"] = m["final_omega"] / E.omega_scale          # wheel-speed drift (share of no-load speed)
    m["energy_elec_J_per_s"] = m["energy_elec_J"] / T
    m["energy_copper_J_per_s"] = m["energy_copper_J"] / T
    m["command_at_limit_frac"] = float(np.mean(np.abs(res.action) >= 0.98)) if res.action.size else 0.0
    return m


SUMMARY_KEYS = ("final_omega_frac", "peak_omega_frac", "saturated_frac", "command_at_limit_frac", "energy_elec_J_per_s",
                "energy_copper_J_per_s", "total_variation_per_s", "action_hf_share", "osc_band_share_2_8hz",
                "strong_reversals_per_s", "rms_theta_deg")


def summarize(rows: list) -> dict:
    from rwrl.evaluate import wilson
    n = len(rows)
    k = sum(r["success"] for r in rows)
    s = {"episodes": n, "successes": k, "success_rate": k / n if n else math.nan, "success_ci95": wilson(k, n),
         "median_duration_s": float(np.median([r["duration"] for r in rows])) if n else math.nan,
         "chatter_trips": sum(r["diag_provisional_chatter_trip_s"] is not None for r in rows)}
    for key in SUMMARY_KEYS:                                   # all episodes (failed included), as in #80 P1b
        v = np.array([r[key] for r in rows], float)
        s[key] = {"mean": float(np.mean(v)), "median": float(np.median(v)), "p95": float(np.percentile(v, 95))} if n else None
    return s


def _cell(args):
    """One (delay, suite, controller) cell: every seed of the stage. Picklable for worker processes."""
    spec, stage, d, suite, cs, params_path = args
    import rwrl._rwp  # noqa: F401
    import rwp
    s = spec["scenarios"][suite]
    env = make_env(spec, d, s["seconds"], params_path)
    ctrl = build_controller(cs, env, params=rwp.load(params_path))
    rows = []
    for seed in episode_seeds(spec, stage, suite):
        res = run_episode(env, ctrl, seed, scenario_options(spec, suite, seed))
        m = episode_metrics(res, env.unwrapped)
        m.update(controller=cs["name"], delay=d, suite=suite, seed=seed)
        rows.append(m)
    return d, suite, cs["name"], rows


def evaluate(spec, stage, controllers: list, params_path=None, suites=None, delays=None, log=print, workers=1,
             final_token=None) -> dict:
    """Every controller on every (delay, suite) with identical seeds. Returns {ctrl: {delay: {suite: summary}}} and rows.
    Every episode is fully determined by its seed, so workers > 1 gives identical results (tested)."""
    if stage not in RANGES_66:
        raise ProtocolError(f"unknown stage {stage!r}")
    if stage == "heldout" and not _final_lock_matches(final_token):
        raise ProtocolError("held-out seeds are evaluated only by the one-time final (check_final_allowed + start_final)")
    pinfo = params_info(params_path or spec["model"]["params"])
    jobs = [(spec, stage, d, suite, cs, pinfo["path"]) for d in (delays or spec["conditions"]["delays"])
            for suite in (suites or list(spec["scenarios"])) for cs in controllers]
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            cells = pool.map(_cell, jobs, chunksize=1)
    else:
        cells = [_cell(j) for j in jobs]
    out, rows_all = {}, []
    for d, suite, name, rows in cells:
        ss = summarize(rows)
        out.setdefault(name, {}).setdefault(str(d), {})[suite] = ss
        rows_all += rows
        log(f"{stage:11s} delay {d} {suite:12s} {name:22s} success {ss['successes']}/{ss['episodes']} "
            f"drift {ss['final_omega_frac']['median']:.2f} chatter {ss['chatter_trips']}")
    return {"summaries": out, "rows": rows_all, "params": pinfo}


# ---------------------------------------------------------------------------------------------- provisional criteria
def check_criteria(spec, summaries) -> dict:
    """The two retained #66 conditions, with the PROVISIONAL definitions of the protocol, for each PPO controller.
    sustained oscillation (every delay and suite): mean strong reversals per second <= limit (and, only if the protocol
    sets one, mean 2-8 Hz command share <= limit)
    chatter (nominal delay): the provisional chatter rule never trips in any episode"""
    cr = spec["criteria"]
    nominal = str(spec["conditions"]["nominal_delay"])
    out = {"status": spec["criteria"].get("status", "PROVISIONAL"), "per_controller": {}}
    for c in spec["controllers"]["ppo"]:
        name = c["name"]
        osc, chat = {}, {}
        for d, by_suite in summaries.get(name, {}).items():
            for suite, s in by_suite.items():
                ok = s["strong_reversals_per_s"]["mean"] <= cr["oscillation_max_strong_reversals_per_s"]
                if "oscillation_max_band_share_2_8hz" in cr:       # optional second limit, only if the team sets one
                    ok = ok and s["osc_band_share_2_8hz"]["mean"] <= cr["oscillation_max_band_share_2_8hz"]
                osc[f"delay{d}/{suite}"] = bool(ok)
                if d == nominal:
                    chat[suite] = s["chatter_trips"] == 0
        out["per_controller"][name] = {"no_sustained_oscillation": all(osc.values()) if osc else None, "oscillation": osc,
                                       "no_chatter_stop_nominal_delay": all(chat.values()) if chat else None, "chatter": chat}
    return out


# -------------------------------------------------------------------------------------------------------- tuning
def tune(spec, params_path=None, log=print, workers=1) -> dict:
    """Grid over the classical design weights on TUNING seeds at the nominal delay; rule from [tuning]:
    highest success rate over the tuning suites, ties within `success_tie` broken by lowest mean electrical power."""
    t = spec["tuning"]
    nominal = int(spec["conditions"]["nominal_delay"])
    pinfo = params_info(params_path or spec["model"]["params"])
    best = {}
    for kind in ("lqr", "lqg"):
        grid = []
        for qw in t["q_omega"]:
            for r in t["r"]:
                for ps in (t["process_std"] if kind == "lqg" else [None]):
                    c = {"name": f"{kind}_q{qw}_r{r}" + (f"_p{ps}" if ps else ""), "kind": kind, "q_omega": qw, "r": r,
                         "design_delay": nominal}
                    if ps:
                        c["process_std"] = ps
                    grid.append(c)
        res = evaluate(spec, "tuning", grid, pinfo["path"], suites=t["suites"], delays=[nominal], log=log,
                       workers=workers)["summaries"]
        scored = []
        for c in grid:
            S = [res[c["name"]][str(nominal)][s] for s in t["suites"]]
            succ = float(np.mean([x["success_rate"] for x in S]))
            power = float(np.mean([x["energy_elec_J_per_s"]["mean"] for x in S]))
            scored.append((succ, power, c))
        top = max(s for s, _, _ in scored)
        cand = [x for x in scored if x[0] >= top - float(t["success_tie"])]
        succ, power, c = min(cand, key=lambda x: x[1])
        best[kind] = {k: v for k, v in c.items() if k != "name"}
        best[kind].update(name=f"p9_{kind}", tuning_success=succ, tuning_power_W=power)
    return {"weights": best, "params_sha256": pinfo["sha256"], "params_role": pinfo["role"],
            "is_cad_estimate": pinfo["is_cad_estimate"], "protocol_sha256": sha256(spec["_path"])}


# -------------------------------------------------------------------------------------------------- freeze / final
def code_files(spec) -> list:
    """Every file whose change could change a comparison result: the #66 code, the simulator and metrics (rwrl), the rwp
    physics, the training/base configuration that defines the sensors and actuator, and its environment config."""
    files = {RL_DIR / f for f in CODE_FILES}
    for g in CODE_GLOBS:
        files |= {Path(x) for x in RL_DIR.glob(g)} if not g.startswith("..") else {Path(x) for x in RL_DIR.parent.glob(g[3:])}
    base = _rel(spec["model"]["base_config"])
    files.add(Path(base))
    try:
        env_cfg = tomllib.load(open(base, "rb")).get("env", {}).get("config")
        if env_cfg:
            files.add(Path(base).parent / env_cfg)
    except (OSError, tomllib.TOMLDecodeError):
        pass
    return sorted(f.resolve() for f in files if Path(f).is_file() and "__pycache__" not in str(f))


def code_hashes(spec=None) -> dict:
    if spec is None:
        return {f: sha256(RL_DIR / f) for f in CODE_FILES}
    root = RL_DIR.parent.resolve()
    return {str(f.relative_to(root)): sha256(f) for f in code_files(spec)}


def _write_once(path, rec):
    """Create path atomically; refuse if it exists (O_EXCL: two processes cannot both create it)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError:
        raise ProtocolError(f"{path} exists: this step is done once") from None
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


def freeze(spec, tuned_path) -> dict:
    if spec["meta"].get("status") != "AGREED":
        raise ProtocolError("protocol status is not AGREED: its definitions and limits are provisional until the team "
                            "agrees them (record the agreement reference in [meta])")
    if not spec["meta"].get("agreement_ref"):
        raise ProtocolError("[meta] agreement_ref (link to the team's agreement) is empty")
    tuned = json.loads(Path(tuned_path).read_text())
    pinfo = params_info(spec["model"]["params"])
    if not pinfo["is_calibrated"]:
        raise ProtocolError("model is not a reviewed calibrated parameter file: " + "; ".join(pinfo["calibration_problems"]))
    if tuned.get("params_sha256") != pinfo["sha256"]:
        raise ProtocolError("tuned weights were made on a different model file")
    if tuned.get("stage") != "tuning" or tuned.get("protocol_sha256") != sha256(spec["_path"]):
        raise ProtocolError("tuned weights do not come from the tuning stage of this protocol")
    rec = {"protocol": spec["_path"], "protocol_sha256": sha256(spec["_path"]), "code": code_hashes(spec),
           "params": pinfo, "tuned_weights": str(Path(tuned_path).resolve()), "tuned_sha256": sha256(tuned_path),
           "policies": {c["name"]: sha256(_rel(c["policy"])) for c in spec["controllers"]["ppo"]},
           "frozen_at": _now()}
    return _write_once(REGISTRY_DIR / FREEZE_NAME, rec)


def check_final_allowed(spec, tuned_path, out_dir):
    """Every guard of the one-time held-out comparison. Raises ProtocolError listing what is missing."""
    problems = []
    if (REGISTRY_DIR / FINAL_LOCK_NAME).exists():
        problems.append(f"{REGISTRY_DIR / FINAL_LOCK_NAME} exists: the held-out comparison was already started once")
    if Path(out_dir).exists():
        problems.append(f"{out_dir} exists")
    fpath = REGISTRY_DIR / FREEZE_NAME
    pinfo = params_info(spec["model"]["params"])
    if not fpath.exists():
        problems.append("no freeze record")
    else:
        fr = json.loads(fpath.read_text())
        if fr["protocol_sha256"] != sha256(spec["_path"]):
            problems.append("protocol changed since the freeze")
        changed = sorted(k for k in set(fr["code"]) | set(code_hashes(spec))
                         if fr["code"].get(k) != code_hashes(spec).get(k))
        if changed:
            problems.append("code or configuration changed since the freeze: " + ", ".join(changed[:5]))
        if fr["params"]["sha256"] != pinfo["sha256"] or fr["params"]["path"] != pinfo["path"]:
            problems.append("model parameter file changed since the freeze")
        if not Path(tuned_path).exists() or fr["tuned_sha256"] != sha256(tuned_path):
            problems.append("tuned weights changed since the freeze")
        for c in spec["controllers"]["ppo"]:
            if fr["policies"].get(c["name"]) != sha256(_rel(c["policy"])):
                problems.append(f"policy {c['name']} changed since the freeze")
    if not pinfo["is_calibrated"]:
        problems.append("model is not calibrated (" + "; ".join(pinfo["calibration_problems"]) + ")")
    if spec["meta"].get("status") != "AGREED":
        problems.append("protocol is still PROVISIONAL")
    if problems:
        raise ProtocolError("final comparison refused: " + "; ".join(problems))


def start_final(spec, tuned_path, out_dir) -> str:
    """Check every guard, then create the final lock BEFORE any held-out episode runs (a crash or Ctrl+C after seeing
    partial results still leaves the lock). Returns the token evaluate() needs for the held-out stage."""
    check_final_allowed(spec, tuned_path, out_dir)
    token = sha256(REGISTRY_DIR / FREEZE_NAME)
    _write_once(REGISTRY_DIR / FINAL_LOCK_NAME, {"freeze_sha256": token, "out_dir": str(Path(out_dir).resolve()),
                                                  "started_at": _now()})
    return token


def _final_lock_matches(token) -> bool:
    lock = REGISTRY_DIR / FINAL_LOCK_NAME
    if not token or not lock.exists():
        return False
    try:
        return json.loads(lock.read_text()).get("freeze_sha256") == token == sha256(REGISTRY_DIR / FREEZE_NAME)
    except (OSError, ValueError):
        return False


def _now():
    import datetime as _dt
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def controllers_for(spec, tuned: dict | None) -> list:
    out = [dict(c) for c in spec["controllers"]["ppo"]]
    if tuned:
        out += [dict(tuned["weights"][k], name=f"p9_{k}") for k in ("lqr", "lqg")]
        for c in out:
            for k in ("tuning_success", "tuning_power_W"):
                c.pop(k, None)
    for c in spec["controllers"].get("reference", []):
        out.append(dict(c))
    return out
