"""Non-invasive system identification of the assembled P9 from logged lean, gyro rate and sent duty (no wheel sensor).

Model: the rwp equations with direct drive (N = 1, so b = c = I_w + I_m), voltage-mode motor with a current limit,
wheel friction, inductance neglected. With J_B = a - c (body about the pivot; rwp's J_pivot = a includes the wheel):
    theta_dd = alpha sin(theta) + p cos(theta) - beta z - c_p theta_dot          (theta from the operator's zero)
    z        = clip(u_e - w, -s, s) - phi_v w - phi_c tanh(w / eps)            net wheel torque / (K_t V / R)
    w_dot    = z / tau                                                         w = wheel speed / no-load speed (hidden)
    u_e      = sign(u(k-d)) max(0, |u(k-d)| - d0)                              delay d steps, deadband d0
    alpha = m g h / J_B   beta = K_t V / (R J_B)   tau = R c / K_t^2   s = I_max R / V
(tau is the CLAMPED-body wheel time constant: the relative wheel speed obeys w_dot = z / tau - theta_dd / omega_nl and
theta_dd averages ~0 while balancing; checked against the simulator's true wheel speed, rms error 0.0002 of no-load)
    phi_v = b_w R / K_t^2   phi_c = tau_c R / (K_t V)   theta_e = atan2(-p, alpha) (zero error)   c_p = b_p / J_B
Wheel friction reacts on the body with the same gain beta as the motor (it acts between wheel and body), which is why it
sits inside z. All of these are identifiable in principle from lean/gyro/duty logs if the command is excited (dither or
pushes); the individual physical values need priors: J_B = g (m h) / alpha needs m h; K_t and R also need c and V.
CAD values with uncertainty are used for those priors until a non-invasive measurement replaces them.
Every number produced here is labelled IDENTIFIED (from logs) or CAD/ESTIMATE. Nothing is labelled measured.

Method (variable projection): given the nonlinear parameters (tau, phi_c, phi_v, s; d and d0 on a grid) the hidden w is
simulated from the logged command and the model is linear in (alpha, p, beta, c_p): least squares on theta_dd, taken
as the forward difference of the logged gyro rate over each control period (exact for a zero-order-hold command). The
nonlinear parameters are found by a coarse grid followed by bounded least squares. Uncertainty: moving-block bootstrap
over 1 s blocks with a warm-started refit (residuals are autocorrelated, so plain least-squares intervals are too narrow).
Validated on simulator logs with known truth (scripts/p9_sysid_validate.py); see p9/docs/P9_SYSID.md for the limits.
"""
from __future__ import annotations

import math

import numpy as np

G = 9.81
EPS_W = 0.002                                    # tanh width of Coulomb friction in w units (eps_c / omega_nl ~ 0.5/667)
TAU_GRID = np.geomspace(0.2, 6.0, 13)
DELAYS = (0, 1, 2, 3, 4)
SAT_GRID = (0.15, 0.25, 0.4, 0.6, 1.0, 2.0)      # current limit in duty units (2.0 = no limit within |u - w| <= 2)
DB_GRID = (0.0, 0.03, 0.06, 0.1)                 # deadband (duty)
BOUNDS = {"tau": (0.1, 20.0), "phi_c": (0.0, 0.3), "phi_v": (0.0, 2.0), "sat": (0.05, 2.0)}
NONLIN = ("tau", "phi_c", "phi_v", "sat")
LINEAR = ("alpha", "p", "beta", "c_p")
CAD_PRIORS = {   # (value, relative 1-sigma) - CAD/estimate, NOT measured; p9_estimate_v0.toml / P9_85_mass_props
    "m_h": (0.62 * 0.115, 0.15),        # kg m: m 0.62 kg x h 0.115 m (assumed densities, nuts included)
    "c": (4.1e-4 + 2.0e-5, 0.25),       # kg m^2: wheel + 12 M8 nuts (CAD) + typical RS-775 rotor (catalogue)
    "V": (12.0, 0.03),                  # V: bench supply setpoint (reported); duty x V = motor voltage (averaged model)
}


def effective_command(u, d=0, db=0.0):
    u = np.asarray(u, float)
    ud = np.concatenate([np.zeros(d), u[:len(u) - d]]) if d else u.copy()
    if db:
        ud = np.sign(ud) * np.maximum(0.0, np.abs(ud) - db)
    return ud


def wheel_state(ue, t, tau, sat=2.0, phi_v=0.0, phi_c=0.0, w0=0.0):
    """(w, z): hidden normalised wheel speed and net wheel torque from the effective command (explicit per sample;
    dt / tau <= 0.1 for tau >= 0.1 s at 100 Hz, so the explicit step is accurate)."""
    dt = np.diff(t, append=t[-1] + (t[-1] - t[-2] if len(t) > 1 else 0.01))
    n = len(ue)
    w, z = np.empty(n), np.empty(n)
    x = w0
    ue_l, dt_l = ue.tolist(), dt.tolist()
    inv = 1.0 / tau
    for k in range(n):
        e = ue_l[k] - x
        e = sat if e > sat else (-sat if e < -sat else e)
        zk = e - phi_v * x - phi_c * math.tanh(x / EPS_W)
        w[k], z[k] = x, zk
        x += dt_l[k] * inv * zk
    return w, z


def lowpass_w(u, t, tau, d=0):
    """The p9_core w_hat filter (first-order, no limit, no friction) applied offline."""
    ue = effective_command(u, d)
    a = 1.0 - np.exp(-np.diff(t, append=t[-1] + np.median(np.diff(t))) / tau)
    w = np.empty_like(ue)
    x = 0.0
    for k in range(len(ue)):
        w[k] = x
        x += a[k] * (ue[k] - x)
    return w, ue


def forward_diff(y, t):
    """(y[k+1] - y[k]) / (t[k+1] - t[k]); NaN for the last sample. With a zero-order-hold command this is the mean
    acceleration over the control period in which u(k-d) acted. (A smoothed derivative mixes several commands: it
    biased every estimate in the synthetic check of 2026-12-12.)"""
    out = np.full(len(y), np.nan)
    out[:-1] = np.diff(y) / np.diff(t)
    return out


def rate_extrapolated(theta_dot, t):
    """theta_dot at sample k predicted from samples k-1 and k-2 (linear extrapolation). Used instead of theta_dot[k]
    in every regressor: theta_dot[k] carries the gyro noise n_k that also enters y[k] = (theta_dot[k+1] - theta_dot[k])
    / dt with weight -1/dt, which would bias the fit (errors in variables); a lagged rate instead biases it during
    fast motion (falls). Second-order extrapolation from older samples avoids both."""
    r = np.empty_like(theta_dot)
    r[0] = theta_dot[0]
    if len(r) > 1:
        r[1] = theta_dot[0]
    if len(r) > 2:
        dt1, dt2 = t[2:] - t[1:-1], t[1:-1] - t[:-2]
        r[2:] = theta_dot[1:-1] + (theta_dot[1:-1] - theta_dot[:-2]) * dt1 / dt2
    return r


def complementary(theta, theta_dot, t, tau_cf=0.5):
    """Lean from the integrated gyro rate (second-order Adams-Bashforth, samples up to k-1 only, see
    rate_extrapolated), pulled slowly (time constant tau_cf) to the logged lean: less noise and lag than the logged
    lean, no drift."""
    out = np.empty_like(theta)
    x = theta[0]
    for k in range(len(theta)):
        if k:
            dt = t[k] - t[k - 1]
            rate = theta_dot[k - 1] if k < 2 else 1.5 * theta_dot[k - 1] - 0.5 * theta_dot[k - 2]
            x = x + rate * dt
            x += (theta[k] - x) * (1.0 - math.exp(-dt / tau_cf))
        out[k] = x
    return out


class _Data:
    """Per-log fixed arrays (everything that does not depend on the nonlinear parameters)."""

    def __init__(self, log, max_lean_deg=15.0, skip_s=0.2):
        t, thd = log.t, log.theta_dot
        self.t, self.u = t, log.u
        th = complementary(log.theta, thd, t)
        self.y = forward_diff(thd, t)
        thd_k = rate_extrapolated(thd, t)                # never theta_dot[k] itself (see rate_extrapolated)
        thd_prev = np.concatenate([[thd[0]], thd[:-1]])
        dt = np.diff(t, append=t[-1] + (t[-1] - t[-2]))
        th_mid = th + 0.5 * dt * thd_k                    # lean at the middle of the control period
        # damping regressor: the k-1 rate (noise variance sigma^2; the extrapolated rate has 5 sigma^2, which biases
        # the fit through errors in variables; the one-step lag costs ~1 % in alpha during falls, checked 2026-12-12)
        self.F = np.column_stack([np.sin(th_mid), np.cos(th_mid), -thd_prev])
        self.ok = ((np.abs(np.degrees(th)) < max_lean_deg) & (t - t[0] >= skip_s) & np.isfinite(self.y)
                   & np.all(np.isfinite(self.F), axis=1) & np.isfinite(self.u))
        self.name = log.name


FIXED_ALPHA = None    # set through identify(alpha_fixed=...): alpha known from a motor-off release test


def _design(data, nl, d, db):
    X, Y = [], []
    for D in data:
        ue = effective_command(D.u, d, db)
        _, z = wheel_state(ue, D.t, nl["tau"], nl["sat"], nl["phi_v"], nl["phi_c"])
        if FIXED_ALPHA is None:
            X.append(np.column_stack([D.F[:, 0], D.F[:, 1], -z, D.F[:, 2]])[D.ok])
            Y.append(D.y[D.ok])
        else:   # alpha known: move alpha sin(theta) to the left-hand side; a zero column keeps the coefficient layout
            X.append(np.column_stack([np.zeros(len(z)), D.F[:, 1], -z, D.F[:, 2]])[D.ok])
            Y.append((D.y - FIXED_ALPHA * D.F[:, 0])[D.ok])
    return np.vstack(X), np.concatenate(Y)


def _project(X, y, idx=None):
    if idx is not None:
        X, y = X[idx], y[idx]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ coef
    if FIXED_ALPHA is not None:
        coef = coef.copy()
        coef[0] = FIXED_ALPHA
    return coef, r


def _refine(data, nl0, d, db, idx=None, max_nfev=60):
    from scipy.optimize import least_squares
    lo = np.array([math.log(BOUNDS["tau"][0])] + [BOUNDS[k][0] for k in NONLIN[1:]])
    hi = np.array([math.log(BOUNDS["tau"][1])] + [BOUNDS[k][1] for k in NONLIN[1:]])
    x0 = np.clip(np.array([math.log(nl0["tau"])] + [nl0[k] for k in NONLIN[1:]]), lo + 1e-9, hi - 1e-9)

    def unpack(x):
        return {"tau": math.exp(x[0]), "phi_c": x[1], "phi_v": x[2], "sat": x[3]}

    def res(x):
        X, y = _design(data, unpack(x), d, db)
        return _project(X, y, idx)[1]
    sol = least_squares(res, x0, bounds=(lo, hi), diff_step=[0.02, 0.01, 0.01, 0.01], max_nfev=max_nfev)
    nl = unpack(sol.x)
    X, y = _design(data, nl, d, db)
    coef, r = _project(X, y, idx)
    return nl, coef, float(r @ r), (X, y)


def _params(nl, coef, d, db):
    a, p, b, cp = coef
    out = dict(nl, alpha=float(a), p=float(p), beta=float(b), c_p=float(cp), d=int(d), deadband=float(db))
    # tau and phi_v trade off in balancing data (only about (1 + phi_v) / tau is seen when the wheel moves slowly):
    # tau_eff, the wheel's small-signal time constant including viscous friction, is the identifiable combination
    out["tau_eff"] = float(nl["tau"] / (1.0 + nl["phi_v"]))
    out["theta_e_deg"] = math.degrees(math.atan2(-p, a)) if a > 0 else math.nan
    return out


def identify(logs, n_boot=100, block_s=1.0, seed=0, delays=DELAYS, dbs=DB_GRID, refine=True, alpha_fixed=None) -> dict:
    """Identify the model above from one or more logs. Returns the estimate, bootstrap CI95, profiles of the discrete
    choices, fit quality, an excitation measure and identifiability flags. alpha_fixed: alpha from a motor-off release
    test (identify_release) - recommended, because alpha and tau trade off in balancing data (see P9_SYSID.md)."""
    global FIXED_ALPHA
    FIXED_ALPHA = alpha_fixed
    try:
        out = _identify(logs, n_boot, block_s, seed, delays, dbs, refine)
    finally:
        FIXED_ALPHA = None
    out["alpha_fixed"] = alpha_fixed
    return out


def _identify(logs, n_boot, block_s, seed, delays, dbs, refine) -> dict:
    logs = list(logs) if isinstance(logs, (list, tuple)) else [logs]
    data = [_Data(lg) for lg in logs]
    n = int(sum(D.ok.sum() for D in data))
    if n < 300:
        raise ValueError(f"only {n} usable samples - need at least 3 s of balancing data")
    # 1) coarse grid, no friction: (d, d0) at a middle (tau, s), then (tau, s), then (d, d0) again
    sse = {}

    def grid(tau, sat, d, db):
        key = (tau, sat, d, db)
        if key not in sse:
            X, y = _design(data, {"tau": tau, "sat": sat, "phi_v": 0.0, "phi_c": 0.0}, d, db)
            r = _project(X, y)[1]
            sse[key] = float(r @ r)
        return sse[key]
    tau0, sat0 = TAU_GRID[len(TAU_GRID) // 2], 2.0
    d_b, db_b = min(((d, db) for d in delays for db in dbs), key=lambda k: grid(tau0, sat0, *k))
    tau_b, sat_b = min(((t_, s_) for t_ in TAU_GRID for s_ in SAT_GRID), key=lambda k: grid(k[0], k[1], d_b, db_b))
    d_b, db_b = min(((d, db) for d in delays for db in dbs), key=lambda k: grid(tau_b, sat_b, *k))
    nl0 = {"tau": float(tau_b), "phi_c": 0.0, "phi_v": 0.0, "sat": float(sat_b)}
    # 2) continuous refinement of (tau, phi_c, phi_v, s), then profiles over d and d0 at the refined values
    if refine:
        nl, coef, s_best, (X, y) = _refine(data, nl0, d_b, db_b)
    else:
        X, y = _design(data, nl0, d_b, db_b)
        coef, r = _project(X, y)
        nl, s_best = nl0, float(r @ r)

    def sse_at(d, db):
        Xd, yd = _design(data, nl, d, db)
        r = _project(Xd, yd)[1]
        return float(r @ r)
    d_prof = {int(d): sse_at(d, db_b) / s_best for d in delays}
    db_prof = {float(db): sse_at(d_b, db) / s_best for db in dbs}
    yv = y - y.mean()
    r2 = 1.0 - s_best / float(yv @ yv)
    est = _params(nl, coef, d_b, db_b)
    # excitation: share of the net wheel torque's variance not explained by lean and rate (0 = pure state feedback,
    # where gravity and motor gains cannot be separated whatever the fit says)
    A = X[:, [0, 1, 3]]
    zz = X[:, 2]
    rz = zz - A @ np.linalg.lstsq(A, zz, rcond=None)[0]
    excitation = float(np.var(rz) / np.var(zz)) if np.var(zz) > 0 else 0.0
    # 3) moving-block bootstrap (blocks never cross logs; d and d0 held at the estimate)
    seg = np.concatenate([np.full(int(D.ok.sum()), i) for i, D in enumerate(data)])
    dt = float(np.median(np.diff(logs[0].t)))
    L = max(2, int(round(block_s / dt)))
    starts = np.array([s for s in range(0, n - L + 1) if seg[s] == seg[s + L - 1]])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([np.arange(s, s + L) for s in rng.choice(starts, size=max(1, n // L))])
        if refine:
            nlb, cb, _, _ = _refine(data, nl, d_b, db_b, idx=idx, max_nfev=25)
        else:
            nlb, cb = nl, _project(X, y, idx)[0]
        boots.append(_params(nlb, cb, d_b, db_b))
    keys = ("alpha", "beta", "tau", "tau_eff", "theta_e_deg", "c_p", "sat", "phi_c", "phi_v")
    ci = {k: [float(np.nanpercentile([b[k] for b in boots], 2.5)), float(np.nanpercentile([b[k] for b in boots], 97.5))]
          for k in keys}
    rel = lambda k: (ci[k][1] - ci[k][0]) / abs(est[k]) if est[k] else math.inf  # noqa: E731
    # the point estimate outside its own bootstrap interval means the estimator is biased on resampled data:
    # the interval then understates the uncertainty (seen for alpha/tau without alpha_fixed in the synthetic checks)
    outside = [k for k in keys if math.isfinite(est[k]) and not ci[k][0] <= est[k] <= ci[k][1]]
    at_bound = {k: bool(min(abs(est[k] - BOUNDS[k][0]), abs(est[k] - BOUNDS[k][1])) < 1e-3 * max(1.0, abs(est[k])))
                for k in NONLIN}
    ident = {"alpha": rel("alpha") < 0.4, "beta": rel("beta") < 0.4, "tau": rel("tau") < 1.0 and not at_bound["tau"],
             "tau_eff": rel("tau_eff") < 1.0,
             "theta_e": (ci["theta_e_deg"][1] - ci["theta_e_deg"][0]) < 1.5, "sat": rel("sat") < 0.5 and not at_bound["sat"],
             "delay": sorted(d_prof.values())[1] > 1.02 if len(d_prof) > 1 else False}
    return {"estimate": est, "ci95": ci, "r2": float(r2), "samples": n, "logs": [D.name for D in data],
            "excitation_share": excitation, "delay_profile_rel_sse": d_prof, "deadband_profile_rel_sse": db_prof,
            "at_bound": at_bound, "identifiable": ident, "boot": boots, "n_boot": n_boot,
            "estimate_outside_own_ci": outside,
            "warning": None if excitation > 0.2 else "low excitation: command is close to state feedback - estimates unreliable"}


TAU_PROFILE_MULT = (0.5, 2.0)
TAU_PROFILE_FLAT = 0.005     # SSE rises by less than 0.5 % when tau is halved AND doubled: the logs cannot tell them apart


def tau_profile(logs, ident: dict, mults=TAU_PROFILE_MULT) -> dict:
    """Is tau identifiable from these logs? tau is held at mults x the estimate and (phi_c, phi_v, sat) plus the linear
    part are refitted. If the fit is (almost) as good at half and at twice the estimate, the data cannot support a tau
    estimate, whatever the bootstrap says (the bootstrap only resamples noise around one optimum). Validated on
    simulator logs in scripts/p9_tau87.py."""
    from scipy.optimize import least_squares
    global FIXED_ALPHA
    logs = list(logs) if isinstance(logs, (list, tuple)) else [logs]
    e = ident["estimate"]
    FIXED_ALPHA = ident.get("alpha_fixed")
    try:
        data = [_Data(lg) for lg in logs]
        d, db = int(e["d"]), float(e["deadband"])
        keys = ("phi_c", "phi_v", "sat")
        lo = np.array([BOUNDS[k][0] for k in keys])
        hi = np.array([BOUNDS[k][1] for k in keys])
        x0 = np.clip(np.array([e[k] for k in keys]), lo + 1e-6, hi - 1e-6)

        def sse(tau, x):
            X, y = _design(data, {"tau": tau, "phi_c": x[0], "phi_v": x[1], "sat": x[2]}, d, db)
            r = _project(X, y)[1]
            return float(r @ r)
        base = sse(e["tau"], x0)
        rel = {}
        for m in mults:
            tau = min(max(m * e["tau"], BOUNDS["tau"][0]), BOUNDS["tau"][1])
            sol = least_squares(lambda x: _project(*_design(data, {"tau": tau, "phi_c": x[0], "phi_v": x[1], "sat": x[2]},
                                                            d, db))[1], x0, bounds=(lo, hi), diff_step=0.01, max_nfev=60)
            rel[str(m)] = sse(tau, sol.x) / base
    finally:
        FIXED_ALPHA = None
    rise = min(rel.values()) - 1.0
    return {"sse_rel": rel, "min_rise": float(rise), "flat": bool(rise < TAU_PROFILE_FLAT), "threshold": TAU_PROFILE_FLAT}


def identify_release(logs, max_lean_deg=15.0, min_lean_deg=0.0, n_boot=500, seed=0, damping=False) -> dict:
    """Motor-OFF release test (pendulum released near upright with the motor disabled, caught before the stop):
        theta_dd = alpha sin(theta) + p cos(theta) [- c_p theta_dot]       (linear least squares)
    gives alpha = m g h / J_B and the balance point theta_e without any motor model. No damping term by default: in a
    release theta_dot grows almost in proportion to theta, so a noisy rate regressor biases alpha (seen in the
    synthetic check); pivot damping is ~1 % of the gravity term for P9 (b_p estimate), which bounds that omission.
    Logs must have u == 0 throughout (checked). Bootstrap over whole releases when there are >= 3, else over 0.2 s
    blocks."""
    logs = list(logs) if isinstance(logs, (list, tuple)) else [logs]
    Xs, ys, groups = [], [], []
    for i, lg in enumerate(logs):
        if np.any(np.abs(lg.u) > 1e-9):
            raise ValueError(f"{lg.name}: motor command is not zero - not a motor-off release")
        D = _Data(lg, max_lean_deg=max_lean_deg, skip_s=0.0)
        ok = D.ok & (np.abs(np.degrees(lg.theta)) >= min_lean_deg)
        F = D.F if damping else D.F[:, :2]
        Xs.append(F[ok]); ys.append(D.y[ok]); groups.append(np.full(int(ok.sum()), i))
    X, y, g = np.vstack(Xs), np.concatenate(ys), np.concatenate(groups)
    if len(y) < 30:
        raise ValueError(f"only {len(y)} usable samples")
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ coef

    def pars(c):
        return {"alpha": float(c[0]), "theta_e_deg": math.degrees(math.atan2(-c[1], c[0])),
                "c_p": float(c[2]) if len(c) > 2 else math.nan}
    rng = np.random.default_rng(seed)
    bs = []
    if len(logs) >= 3:
        for _ in range(n_boot):
            pick = rng.integers(0, len(logs), len(logs))
            idx = np.concatenate([np.flatnonzero(g == j) for j in pick])
            bs.append(pars(np.linalg.lstsq(X[idx], y[idx], rcond=None)[0]))
        method = "bootstrap over releases"
    else:
        L = 20
        starts = np.arange(0, len(y) - L + 1)
        for _ in range(n_boot):
            idx = np.concatenate([np.arange(s, s + L) for s in rng.choice(starts, size=max(1, len(y) // L))])
            bs.append(pars(np.linalg.lstsq(X[idx], y[idx], rcond=None)[0]))
        method = "moving-block bootstrap (0.2 s) - fewer than 3 releases, interval likely too narrow"
    ci = {k: [float(np.nanpercentile([b[k] for b in bs], 2.5)), float(np.nanpercentile([b[k] for b in bs], 97.5))]
          for k in (("alpha", "theta_e_deg", "c_p") if damping else ("alpha", "theta_e_deg"))}
    yv = y - y.mean()
    return {"estimate": pars(coef), "ci95": ci, "ci_method": method, "samples": int(len(y)), "releases": len(logs),
            "r2": float(1 - (r @ r) / (yv @ yv)), "logs": [lg.name for lg in logs]}


def _rel_width(ci, x):
    return (ci[1] - ci[0]) / abs(x) if x else math.inf


def physical(ident: dict, priors=None, n=4000, seed=1) -> dict:
    """Map identified combinations to physical parameters with priors (Monte Carlo over bootstrap x priors)."""
    pr = dict(CAD_PRIORS, **(priors or {}))
    rng = np.random.default_rng(seed)
    B = ident["boot"]
    pick = rng.integers(0, len(B), n)
    get = lambda k: np.array([B[i][k] for i in pick])  # noqa: E731
    a_, b_, tau, sat, fv, fc, cp = (get(k) for k in ("alpha", "beta", "tau", "sat", "phi_v", "phi_c", "c_p"))
    draw = lambda k: pr[k][0] * (1 + pr[k][1] * rng.standard_normal(n))  # noqa: E731
    mh, c, V = draw("m_h"), draw("c"), draw("V")
    ok = (a_ > 0) & (b_ > 0) & (mh > 0) & (c > 0)
    J_B = G * mh / a_
    KtR = b_ * J_B / V                               # K_t / R
    Kt = c * V / (tau * b_ * J_B)                    # K_t^2 / R = c / tau and K_t / R = beta J_B / V
    R = Kt / KtR

    def s(x, unit, basis):
        x = x[ok & np.isfinite(x)]
        return {"median": float(np.median(x)), "ci95": [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))],
                "unit": unit, "basis": basis}
    basis = "IDENTIFIED from logs + CAD/estimate priors (m*h, I_w+I_m, V) - not measured"
    out = {"J_pivot_a": s(J_B + c, "kg m^2", basis + " (rwp J_pivot = J_B + I_w + I_m)"), "J_B": s(J_B, "kg m^2", basis),
           "K_t": s(Kt, "N m/A", basis), "R": s(R, "ohm", basis), "omega_nl": s(V / Kt, "rad/s", basis),
           "I_max": s(sat * V / R, "A", basis + " (current limit; 2.0 duty means no limit seen)"),
           "b_w": s(fv * Kt ** 2 / R, "N m s/rad", basis), "tau_c": s(fc * Kt * V / R, "N m", basis),
           "b_p": s(cp * J_B, "N m s/rad", "NOT IDENTIFIABLE in practice: the damping term absorbs IMU/gyro lag "
                    "(50x too large in the simulation check) - keep the CAD/estimate value"),
           "priors_used": {k: {"value": v[0], "rel_sigma": v[1], "basis": "CAD/estimate"} for k, v in pr.items()}}
    est = ident["estimate"]
    out["theta_e_deg"] = {"value": est["theta_e_deg"], "ci95": ident["ci95"]["theta_e_deg"], "unit": "deg",
                          "basis": "IDENTIFIED: gravity-balance lean relative to the operator's zero (= zero error + y_c)"}
    out["delay_steps"] = {"value": est["d"], "basis": "IDENTIFIED (profile)"}
    out["not_identifiable_from_these_logs"] = ["m and h separately (only m*h enters)", "I_w vs I_m split",
                                               "y_c vs operator zero error (both shift the balance point)",
                                               "pivot damping b_p (absorbs sensor lag)",
                                               "wheel Coulomb friction tau_c to better than ~2x (simulation check)",
                                               "tau and viscous friction b_w separately (they trade off; tau_eff = tau / "
                                               "(1 + phi_v) is the identifiable combination). K_t, R, omega_nl, b_w and "
                                               "tau_c are derived from tau and inherit this: usable only when tau_eff is "
                                               "reliable and phi_v is small (p9/evidence/simulation/tau_identifiability.md)"]
    return out


# ---------------------------------------------------------------------- prediction check (#88: calibrated vs original)
def model_from_params(p, d=1, theta_e_deg=0.0) -> dict:
    """The model's parameters implied by an rwp parameter set (e.g. the CAD estimate p9_estimate_v0.toml)."""
    J_B = p.a - p.c
    a = p.m * p.g * p.h / J_B
    return {"alpha": a, "p": -a * math.tan(math.radians(theta_e_deg)), "beta": p.K_t * p.V_s / (p.R * J_B),
            "tau": p.R * p.c / p.K_t ** 2, "sat": p.I_max * p.R / p.V_s, "phi_v": p.b_w * p.R / p.K_t ** 2,
            "phi_c": p.tau_c * p.R / (p.K_t * p.V_s), "c_p": p.b_p / J_B, "d": int(d), "deadband": 0.0}


def predict_lean(log, m, horizon_s=0.2, max_lean_deg=15.0):
    """Open-loop prediction of the lean horizon_s ahead from every sample, driven by the LOGGED commands (the hidden
    wheel state from the whole command history). Returns (predicted, logged) lean in degrees at k + H."""
    t, thd, u = log.t, log.theta_dot, log.u
    th = complementary(log.theta, thd, t)
    ue = effective_command(u, m["d"], m.get("deadband", 0.0))
    _, z = wheel_state(ue, t, m["tau"], m["sat"], m["phi_v"], m["phi_c"])
    dt = float(np.median(np.diff(t)))
    H = max(1, int(round(horizon_s / dt)))
    pred, true = [], []
    for k in range(0, len(t) - H, 5):
        if abs(math.degrees(th[k])) > max_lean_deg or abs(math.degrees(th[k + H])) > max_lean_deg:
            continue
        x, v = th[k], thd[k]
        for j in range(H):                                  # semi-implicit Euler at the control period
            acc = m["alpha"] * math.sin(x) + m["p"] * math.cos(x) - m["beta"] * z[k + j] - m["c_p"] * v
            v += acc * dt
            x += v * dt
        pred.append(math.degrees(x))
        true.append(math.degrees(th[k + H]))
    return np.array(pred), np.array(true)


def compare_models(logs, original: dict, alpha_fixed=None, n_boot=20, horizon_s=0.2) -> dict:
    """#88: leave-one-log-out. For each balancing log, identify on the OTHER logs, then predict the held-out log's lean
    horizon_s ahead with the identified model and with the original model; MAE and RMSE in degrees."""
    logs = list(logs)
    if len(logs) < 2:
        return {"skipped": "needs at least 2 balancing logs (one held out at a time)"}
    rows = []
    for i, held in enumerate(logs):
        fit = identify([lg for j, lg in enumerate(logs) if j != i], n_boot=n_boot, alpha_fixed=alpha_fixed)
        e = fit["estimate"]
        ident = {k: e[k] for k in ("alpha", "p", "beta", "tau", "sat", "phi_v", "phi_c", "c_p", "d", "deadband")}
        r = {"held_out": held.name}
        for name, m in (("original", original), ("identified", ident)):
            pr, tr = predict_lean(held, m, horizon_s)
            err = pr - tr
            r[name] = {"n": int(err.size), "mae_deg": float(np.mean(np.abs(err))), "rmse_deg": float(np.sqrt(np.mean(err ** 2)))}
        rows.append(r)
    agg = {name: {"mae_deg": float(np.mean([r[name]["mae_deg"] for r in rows])),
                  "rmse_deg": float(np.mean([r[name]["rmse_deg"] for r in rows]))} for name in ("original", "identified")}
    return {"horizon_s": horizon_s, "per_log": rows, "mean": agg}


def balance_point(log, tau=1.0, win_s=1.0, max_lean_deg=5.0) -> dict:
    """Zero-error estimate without a model fit: over 1 s windows, mean lean vs mean (u - w_hat). Where the mean net motor
    drive is zero, gravity torque is zero: the intercept is the balance point relative to the operator's zero."""
    w, _ = lowpass_w(log.u, log.t, tau)
    dt = float(np.median(np.diff(log.t)))
    L = max(2, int(round(win_s / dt)))
    xs, ys = [], []
    for s in range(0, len(log.t) - L + 1, L):
        th = np.degrees(log.theta[s:s + L])
        if np.all(np.abs(th) < max_lean_deg):
            xs.append(float(np.mean(log.u[s:s + L] - w[s:s + L])))
            ys.append(float(np.mean(th)))
    if len(xs) < 4:
        return {"windows": len(xs), "theta_e_deg": None}
    x, y = np.array(xs), np.array(ys)
    A = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(1000):
        i = rng.integers(0, len(x), len(x))
        c, *_ = np.linalg.lstsq(A[i], y[i], rcond=None)
        bs.append(c[0])
    return {"windows": len(xs), "theta_e_deg": float(coef[0]), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "slope_deg_per_duty": float(coef[1]), "tau_assumed_s": tau}


def run_summary(log, cutoff_deg=None, max_duty=None, tau=1.0) -> dict:
    """Timing, balancing target, saturation and wind-up indicators for one run."""
    from hwprep.balance import longest_in_band
    md = max_duty if max_duty is not None else (log.meta.get("max_duty") if isinstance(log.meta.get("max_duty"), (int, float)) else 1.0)
    cut = cutoff_deg if cutoff_deg is not None else float(log.meta.get("cutoff_deg", 20.0))
    t, th = log.t, np.degrees(log.theta)
    dt = np.diff(t)
    period = float(np.median(dt)) if dt.size else math.nan
    longest, start = longest_in_band(t, th, 5.0, 2 * period) if t.size > 1 else (0.0, math.nan)
    sat = np.abs(log.u) >= 0.98 * md
    runs, cur = [], 0
    for s_ in sat:
        cur = cur + 1 if s_ else 0
        runs.append(cur)
    w, _ = lowpass_w(log.u, t, tau) if t.size else (np.zeros(0), None)
    dur = float(t[-1] - t[0] + period) if t.size > 1 else 0.0
    m = {"log": log.name, "format": log.fmt, "excerpt": log.excerpt, "sha256": log.sha256[:16], "rows": int(t.size),
         "duration_s": dur, "reported_seconds": log.meta.get("reported_seconds"), "reported_end": log.meta.get("reported_end"),
         "last_lean_deg": float(th[-1]) if t.size else math.nan,
         "end_inferred": ("fell" if t.size and abs(th[-1]) > cut - 3.0 else "time/other"),
         "longest_within_5deg_s": float(longest), "met_5s_target": bool(longest >= 5.0 - 1e-9),
         "max_abs_lean_deg": float(np.max(np.abs(th))) if t.size else math.nan,
         "rms_lean_deg": float(np.sqrt(np.mean(th ** 2))) if t.size else math.nan,
         "sat_share": float(sat.mean()) if t.size else math.nan,
         "longest_saturated_s": float(max(runs) * period) if runs else 0.0,
         "w_hat_final": float(w[-1]) if w.size else math.nan, "w_hat_max_abs": float(np.max(np.abs(w))) if w.size else math.nan,
         "sample_interval_ms": {"median": period * 1e3, "max": float(dt.max() * 1e3) if dt.size else math.nan},
         "issues": log.issues}
    if log.loop_s is not None and log.loop_s.size:
        ls = log.loop_s * 1e3
        m["loop_ms"] = {"n": int(ls.size), "mean": float(ls.mean()), "p99": float(np.percentile(ls, 99)), "max": float(ls.max())}
    if not log.excerpt and t.size > 200:
        m["balance_point"] = balance_point(log, tau)
    if log.meta.get("reported_seconds") is not None and t.size > 1 and not log.excerpt:
        m["duration_matches_report"] = abs(dur - float(log.meta["reported_seconds"])) <= 0.15
    return m


# ------------------------------------------------------------------------------------------------ synthetic validation
def synthetic_release(truth=None, seed=0, zero_error_deg=1.0, start_deg=2.0, stop_deg=15.0, overrides=None,
                      name="synthetic_release"):
    """Motor-off release in the simulator (duty 0 in the voltage-mode model = motor terminals shorted, a small
    back-EMF drag; the real driver with EN low coasts instead). Returns (RunLog, truth dict)."""
    import rwrl._rwp  # noqa: F401
    from rwp.dynamics import equilibrium_angle
    from .logs import RunLog
    from .robot_sim import SimIO
    io = SimIO(truth=truth, zero_error_deg=zero_error_deg, seed=seed, per_trial_jitter_deg=0.0, overrides=overrides)
    io.begin_trial(1)
    E = io.env.env
    E.x[0], E.x[1], E.x[3] = math.radians(start_deg), 0.0, 0.0
    E.sensors.th_f = E.sensors.thd_f = None          # the IMU/gyro lag filters held the reset's initial angle
    io.obs = E._obs(E.sensors.measure(E.x))
    T, TH, THD = [], [], []
    for k in range(400):
        lean, thd, _ = io.read()
        th = math.radians(lean - io.zero_true)
        if abs(math.degrees(th)) > stop_deg:
            break
        T.append(k * 0.01); TH.append(th); THD.append(thd)
        io.drive(0.0)
        io.wait_until(0)
    p = io.truth
    J_B = p.a - p.c
    tr = {"alpha": p.m * p.g * p.h / J_B, "theta_e_deg": math.degrees(equilibrium_angle(p)) + zero_error_deg,
          "c_p": p.b_p / J_B}
    n = len(T)
    return RunLog(name, "release", np.array(T), np.array(TH), np.array(THD), np.zeros(n), None, None,
                  meta={"synthetic": True}), tr


def synthetic_log(truth=None, seconds=25.0, seed=0, zero_error_deg=1.0, policy=None, name="synthetic", overrides=None):
    """A log in the rl_demo layout generated by the simulator (sensor noise, IMU/gyro lag, delay, deadband) with known
    truth - to validate the pipeline before real logs exist. Returns (RunLog, truth dict)."""
    import rwrl._rwp  # noqa: F401  (puts rwp on sys.path)
    from rwp.dynamics import equilibrium_angle
    from . import V0_ACTOR
    from .evaluate import NumpyPolicy
    from .logs import RunLog
    from .robot_sim import SimIO
    io = SimIO(truth=truth, zero_error_deg=zero_error_deg, seed=seed, per_trial_jitter_deg=0.0, overrides=overrides)
    pol = policy or NumpyPolicy(V0_ACTOR)
    import importlib
    core = importlib.import_module("p9").pi_module("p9_core")
    io.begin_trial(1)
    hist, T, TH, THD, U = [0.0] * 3, [], [], [], []
    for k in range(int(seconds / 0.01)):
        lean, thd, _ = io.read()
        th = math.radians(lean - io.zero_true)
        if abs(math.degrees(th)) > 20.0:
            break
        a = max(-1.0, min(1.0, pol(core.observation(th, thd, hist))))
        io.drive(a)
        T.append(k * 0.01); TH.append(th); THD.append(thd); U.append(a)
        hist = [a] + hist[:-1]
        io.wait_until(0)
    p = io.truth
    c = p.I_w + p.I_m
    # the log's lean = true lean + zero error, so gravity vanishes at (true balance angle + zero error) in log coordinates
    J_B = p.a - p.c                      # rwp: J_pivot = a includes the wheel; theta_dd = (q_th - q_phi) / (a - c) for N = 1
    truth_d = {"alpha": p.m * p.g * p.h / J_B, "beta": p.K_t * p.V_s / (p.R * J_B),
               "tau": p.R * c / p.K_t ** 2, "theta_e_deg": math.degrees(equilibrium_angle(p)) + zero_error_deg,
               "sat": p.I_max * p.R / p.V_s, "phi_v": p.b_w * p.R / p.K_t ** 2, "phi_c": p.tau_c * p.R / (p.K_t * p.V_s),
               "J_B": J_B, "b_w": p.b_w, "tau_c": p.tau_c, "I_max": p.I_max,
               "J_pivot": p.J_pivot, "K_t": p.K_t, "R": p.R, "m_h": p.m * p.h, "c": c, "V": p.V_s, "omega_nl": p.V_s / p.K_t}
    log = RunLog(name, "rl_demo", np.array(T), np.array(TH), np.array(THD), np.array(U), np.array(U), np.zeros(len(T)),
                 meta={"synthetic": True, "max_duty": 1.0, "cutoff_deg": 20.0})
    return log, truth_d
