"""#85: P9 mass properties re-derived from the CAD geometry, with the sensitivity to every assumption, and (when the
team supplies them) the measured masses, gravity torque and release results combined into the parameters.

Reads ONLY the plain JSON member p9_cad_geometry.json of p9/evidence/P9_85_mass_props.zip (centre of mass and radii
of gyration per part, from the P9 CAD by Abdulrahman's helper, uniform density). It never opens world.pkl (a pickle
that can run code when loaded) and does not need trimesh.

    python scripts/p9_mass_props_85.py                              # CAD estimate + sensitivity -> p9/evidence/cad/
    python scripts/p9_mass_props_85.py --masses measured_masses.json  # replace estimated masses by scale readings (g)
    python scripts/p9_mass_props_85.py --gravity-torque-Nm 0.70 --alpha-per-s2 80.1
        # J_B = m g h / alpha (alpha from 10 motor-off releases, p9_analyze_logs / sysid.identify_release),
        # J_pivot = J_B + I_w + I_m  (rwp convention: J_pivot includes the wheel)

Every number written here is labelled: CAD-ESTIMATE (CAD geometry x assumed density/infill or assumed part mass),
MEASURED (entered from a scale/caliper by the team) or DERIVED (computed from the others). Nothing is invented.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

RL = Path(__file__).resolve().parents[1]
ZIP = RL / "p9" / "evidence" / "P9_85_mass_props.zip"
OUT = RL / "p9" / "evidence" / "cad"
G = 9.81
PIVOT_Z_MM = 45.0
ROTATING = ("wheel_printed", "wheel_cover", "lock_ring", "nuts_m8_x12")   # parts that spin with the motor shaft
# The helper's mass assumptions (p9_mass_props.py in the zip), reproduced exactly:
DENSITY_G_CM3 = 1.27
INFILL = {"arm": 0.6, "wheel_printed": 0.95, "wheel_cover": 0.95, "lock_ring": 0.95, "axle": 1.0, "washers_x2": 1.0}
NUT_G = 5.2
MOTOR_G = 350.0
I_M_CATALOGUE = 2.0e-5   # rotor inertia of p9_estimate_v0 (generic RS-775, illustrative); enters alpha only


def load_geometry(zip_path=ZIP):
    with zipfile.ZipFile(zip_path) as z:
        if "p9_cad_geometry.json" not in z.namelist():
            raise SystemExit(f"{zip_path}: no p9_cad_geometry.json")
        geo = json.loads(z.read("p9_cad_geometry.json"))         # JSON only; world.pkl is never read
    h = hashlib.sha256(Path(zip_path).read_bytes()).hexdigest()
    return geo, h


def estimated_masses(geo, density=DENSITY_G_CM3, infill=None, motor_g=MOTOR_G, nut_g=NUT_G):
    inf = dict(INFILL, **(infill or {}))
    m = {k: geo[k]["cad_volume_cm3"] * density * inf[k] for k in inf}
    m["nuts_m8_x12"] = 12 * nut_g
    m["motor_envelope"] = motor_g
    return m


def properties(geo, masses_g, extra_g=0.0, extra_r_mm=0.0, I_m=0.0):
    """Moving-assembly properties. extra_g at extra_r_mm from the pivot models unmodelled parts (screws, IMU, wires)."""
    M = sum(masses_g.values()) + extra_g
    zc = (sum(masses_g[k] * (geo[k]["com_mm"][2] - PIVOT_Z_MM) for k in masses_g) + extra_g * extra_r_mm) / M
    Ip = sum(masses_g[k] / 1000 * geo[k]["k2_about_pivot_mm2"] * 1e-6 for k in masses_g) + extra_g / 1000 * (extra_r_mm / 1000) ** 2
    Iw = sum(masses_g[k] / 1000 * geo[k]["k2_about_wheel_axis_mm2"] * 1e-6 for k in ROTATING if k in masses_g)
    m, h = M / 1000, zc / 1000
    return {"m_kg": m, "h_m": h, "m_h_kg_m": m * h, "gravity_torque_per_rad_Nm": m * G * h, "J_pivot_kgm2": Ip,
            "I_w_kgm2": Iw, "alpha_per_s2": m * G * h / (Ip - Iw - I_m),
            "rotating_mass_g": sum(masses_g[k] for k in ROTATING if k in masses_g)}


def sensitivity(geo):
    """Effect of each assumption on the derived parameters (one at a time; ranges are what-ifs, not measured bounds)."""
    base = properties(geo, estimated_masses(geo), I_m=I_M_CATALOGUE)
    cases = {
        "motor 300 g (assumed 350)": dict(motor_g=300.0), "motor 400 g (assumed 350)": dict(motor_g=400.0),
        "arm infill 0.4 (assumed 0.6)": dict(infill={"arm": 0.4}), "arm infill 1.0 (assumed 0.6)": dict(infill={"arm": 1.0}),
        "density 1.24 g/cm3 (PLA; assumed 1.27)": dict(density=1.24),
        "wheel parts infill 0.8 (assumed 0.95)": dict(infill={"wheel_printed": 0.8, "wheel_cover": 0.8, "lock_ring": 0.8}),
        "M8 nut 4.6 g (assumed 5.2)": dict(nut_g=4.6),
    }
    rows = {}
    for name, kw in cases.items():
        p = properties(geo, estimated_masses(geo, **kw), I_m=I_M_CATALOGUE)
        rows[name] = {k: (p[k] - base[k]) / base[k] for k in ("m_kg", "h_m", "m_h_kg_m", "J_pivot_kgm2", "I_w_kgm2", "alpha_per_s2")}
    for g_, r in ((10.0, 0.0), (20.0, 0.0), (20.0, 120.0)):
        p = properties(geo, estimated_masses(geo), extra_g=g_, extra_r_mm=r, I_m=I_M_CATALOGUE)
        rows[f"+{g_:.0f} g unmodelled at {r:.0f} mm from pivot"] = {
            k: (p[k] - base[k]) / base[k] for k in ("m_kg", "h_m", "m_h_kg_m", "J_pivot_kgm2", "I_w_kgm2", "alpha_per_s2")}
    return base, rows


def combine(geo, masses_g, source, gravity_torque=None, alpha=None, I_m=I_M_CATALOGUE):
    """Parameters from the masses in use, then (if given) the scale gravity torque and the release alpha."""
    p = properties(geo, masses_g, I_m=I_m)
    out = {"from_masses": p, "mass_source": source}
    if gravity_torque is not None:
        mgh = float(gravity_torque)
        if not mgh > 0:
            raise ValueError("gravity torque must be positive (N m per rad of lean = m g h)")
        out["m_h_from_gravity_torque_kg_m"] = mgh / G
        out["h_from_gravity_torque_and_mass_m"] = mgh / G / p["m_kg"]
        if alpha is not None:
            if not alpha > 0:
                raise ValueError("alpha must be positive (1/s^2)")
            J_B = mgh / float(alpha)
            out["J_B_from_releases_kgm2"] = J_B
            out["J_pivot_from_releases_kgm2"] = J_B + p["I_w_kgm2"] + I_m
            out["J_pivot_note"] = "J_pivot = m g h / alpha + I_w (CAD) + I_m (catalogue); rwp's J_pivot includes the wheel"
    return out


def record_toml(base, sens, zip_sha, sources):
    """A filled copy of configs/measured_params_template.toml with the CAD-derivable values (status "CAD")."""
    def unc(key, rel):
        return f"{rel * base[key]:.2g}"
    worst = lambda key: max(abs(r[key]) for r in sens.values())  # noqa: E731
    rows = [
        "# P9 parameters derivable from CAD (#85) - status CAD: NOT measurements. Generated by scripts/p9_mass_props_85.py",
        "# from the JSON member of p9/evidence/P9_85_mass_props.zip (sha256 " + zip_sha + ").",
        "# 'uncertainty' states the largest one-at-a-time change in the sensitivity table of p9/evidence/cad/p9_mass_props_85.md",
        "# (what-if ranges of the mass assumptions), NOT a statistical bound. Values not derivable from CAD stay empty.",
        "", "[meta]", 'name = "p9_cad_85"', "template = false", 'entered_by = "scripts/p9_mass_props_85.py (CAD derivation)"',
        'date = "2026-12-21"', 'issue = "#85"', ""]
    entries = {
        "m": (base["m_kg"], "kg", "CAD", "sum of part masses: CAD volume x assumed density/infill, 12 x 5.2 g nuts, 350 g motor (assumed)", worst("m_kg") * base["m_kg"]),
        "h": (base["h_m"], "m", "CAD", "mass-weighted CAD centre-of-mass height above the pivot", worst("h_m") * base["h_m"]),
        "J_pivot": (base["J_pivot_kgm2"], "kg m^2", "CAD", "sum of m k^2 about the pivot (CAD radii of gyration); includes the wheel", worst("J_pivot_kgm2") * base["J_pivot_kgm2"]),
        "I_w": (base["I_w_kgm2"], "kg m^2", "CAD", "printed wheel, cover, lock ring and 12 nuts about the wheel axis; motor rotor not included", worst("I_w_kgm2") * base["I_w_kgm2"]),
        "N": (1.0, "-", "CAD", "direct drive: wheel on the motor shaft (collet)", None),
    }
    for k, (v, unit, st, method, u) in entries.items():
        rows += [f"[params.{k}]", f"value = {v:.4g}", f'unit = "{unit}"', f'status = "{st}"', f'method = "{method}"',
                 f'source = "{sources}"',
                 f'uncertainty = "{"" if u is None else "not a statistical bound; largest one-at-a-time what-if change " + format(u, ".2g") + " " + unit + " (sensitivity table)"}"', ""]
    for k, unit in (("y_c", "m"), ("I_m", "kg m^2"), ("V_s", "V"), ("K_t", "N m/A"), ("R", "ohm"), ("I_max", "A"),
                    ("b_w", "N m s/rad"), ("tau_c", "N m"), ("b_p", "N m s/rad"), ("theta_max", "deg")):
        rows += [f"[params.{k}]", 'value = ""', f'unit = "{unit}"', 'status = ""', 'method = ""', 'source = ""',
                 'uncertainty = ""', ""]
    return "\n".join(rows)


def md(base, sens, zip_sha, combined=None):
    f = lambda x: f"{100 * x:+.1f} %"  # noqa: E731
    L = ["# P9 mass properties from CAD (#85) - CAD ESTIMATE, nothing measured", "",
         f"Source: `p9/evidence/P9_85_mass_props.zip` (sha256 `{zip_sha}`), member `p9_cad_geometry.json` only: per-part "
         "CAD volume, centre of mass and radii of gyration about the pivot axis (z = 45 mm) and the wheel axis (z = 165 mm), "
         "uniform density. Masses are the helper's assumptions: printed parts 1.27 g/cm3 x infill (arm 0.6, wheel parts "
         "0.95), axle and washers solid at 1.27 g/cm3 as written in the helper, 12 M8 nuts x 5.2 g, motor 350 g "
         "(uniform 44 x 66 mm cylinder). Screws, IMU, wires and tape are not modelled (README: about 10-20 g).", "",
         "## Result (reproduces p9_estimate_v0.toml)", "",
         "| Quantity | CAD estimate | p9_estimate_v0 |", "|---|---|---|",
         f"| moving mass m | {base['m_kg']:.4f} kg | 0.62 kg |",
         f"| pivot to centre of mass h | {base['h_m']:.4f} m | 0.115 m |",
         f"| gravity torque per rad m g h | {base['gravity_torque_per_rad_Nm']:.3f} N m | {0.62 * G * 0.115:.3f} N m |",
         f"| J_pivot (whole moving body incl. wheel, about the pivot) | {base['J_pivot_kgm2']:.5f} kg m^2 | 0.0092 kg m^2 |",
         f"| I_w (wheel + cover + lock ring + nuts, own axis; no rotor) | {base['I_w_kgm2']:.3e} kg m^2 | 4.1e-4 kg m^2 |",
         f"| gravity gain alpha = m g h / (J_pivot - I_w - I_m), I_m 2e-5 (catalogue) | {base['alpha_per_s2']:.1f} 1/s^2 | "
         f"{0.62 * G * 0.115 / (0.0092 - 4.1e-4 - 2e-5):.1f} 1/s^2 |",
         f"| rotating mass | {base['rotating_mass_g']:.0f} g | - |", "",
         "## Sensitivity (one assumption changed at a time; relative change of each result)", "",
         "These ranges are what-if values chosen to show which assumption matters, not measured bounds.", "",
         "| Assumption changed | m | h | m h | J_pivot | I_w | alpha |", "|---|---|---|---|---|---|---|"]
    for name, r in sens.items():
        L.append(f"| {name} | {f(r['m_kg'])} | {f(r['h_m'])} | {f(r['m_h_kg_m'])} | {f(r['J_pivot_kgm2'])} | "
                 f"{f(r['I_w_kgm2'])} | {f(r['alpha_per_s2'])} |")
    L += ["", "Reading: the assumed motor mass dominates m, m h and J_pivot; the printed-wheel infill and the nut mass "
          "dominate I_w. The gravity gain alpha, which sets how fast P9 falls, changes much less than m or J_pivot "
          "because they move together. The non-invasive gravity-torque reading below measures m h directly and removes "
          "the largest assumptions without taking the prototype apart (a spare identical part, if one exists, can be weighed "
          "instead).", "",
          "## What the CAD cannot give", "",
          "- Motor constants (K_t, R, I_m, b_w, tau_c): the motor is an unbranded 12 V 775 with no datasheet. A label "
          "photo or a datasheet is needed; otherwise the model gains come from system identification (#87/#88).",
          "- Pivot friction b_p and the centre-of-mass offset y_c: from the motor-off releases (balance point).",
          "- The assembled values: m h (gravity torque) is measured non-invasively with a kitchen scale under the "
          "wheel end with the arm level (reading x g x lever arm); alpha and the balance point come from 10 motor-off "
          "releases; then J_B = m g h / alpha and J_pivot = J_B + I_w + I_m.", ""]
    if combined:
        L += ["## Combined with team inputs", "", "```json", json.dumps(combined, indent=1), "```", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", default=str(ZIP))
    ap.add_argument("--masses", help="JSON of scale readings in grams, keys as in measured_masses_TEMPLATE.json")
    ap.add_argument("--gravity-torque-Nm", type=float, help="measured m g h (N m per rad), scale under the wheel end")
    ap.add_argument("--alpha-per-s2", type=float, help="gravity gain from the motor-off releases")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    geo, zsha = load_geometry(a.zip)
    base, sens = sensitivity(geo)
    combined = None
    if a.masses or a.gravity_torque_Nm is not None:
        m = estimated_masses(geo)
        src = {k: "CAD-ESTIMATE" for k in m}
        if a.masses:
            given = json.loads(Path(a.masses).read_text())
            unknown = set(given) - set(m)
            if unknown:
                raise SystemExit(f"unknown parts {sorted(unknown)}; expected {sorted(m)}")
            bad = {k: v for k, v in given.items() if not (isinstance(v, (int, float)) and v > 0)}
            if bad:
                raise SystemExit(f"masses must be positive grams (0 = not weighed; leave the key out): {bad}")
            m.update({k: float(v) for k, v in given.items()})
            src.update({k: "MEASURED" for k in given})
        combined = combine(geo, m, src, a.gravity_torque_Nm, a.alpha_per_s2)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if combined is None else "_with_team_inputs"
    (out / f"p9_mass_props_85{tag}.json").write_text(json.dumps(
        {"label": "CAD ESTIMATE - not measured" if combined is None else "CAD + team inputs (see mass_source)",
         "zip_sha256": zsha, "assumptions": {"density_g_cm3": DENSITY_G_CM3, "infill": INFILL, "nut_g": NUT_G,
                                              "motor_g": MOTOR_G}, "estimate": base, "sensitivity": sens,
         "combined": combined}, indent=1))
    (out / f"p9_mass_props_85{tag}.md").write_text(md(base, sens, zsha, combined))
    if combined is None:
        (out / "p9_cad_85_params.toml").write_text(record_toml(
            base, sens, zsha, "P9 CAD (Abdulrahman, P9_85_mass_props.zip 2026-12-09); derivation 2026-12-21"))
    print(md(base, sens, zsha, combined))


if __name__ == "__main__":
    main()
