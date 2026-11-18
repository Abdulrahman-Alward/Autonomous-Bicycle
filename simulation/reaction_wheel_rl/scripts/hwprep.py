"""Hardware-integration preparation tools (Sprint 3: #64, #65, #66, #89-#92). SOFTWARE ONLY - drives no motor.

    .venv/bin/python scripts/hwprep.py synthetic DIR            # write every synthetic fixture (labelled SYNTHETIC)
    .venv/bin/python scripts/hwprep.py contracts [--write]       # data contracts (docs/data_contracts_v0.md)
    .venv/bin/python scripts/hwprep.py imu STREAM.csv [--known F] [--sweep F]     # #81 / #82
    .venv/bin/python scripts/hwprep.py imu-bench BENCH.csv ... [--json]   # raw sensor-frame bench file (quality only)
    .venv/bin/python scripts/hwprep.py bno055-convert BENCH.csv --out DIR/F.csv (--pitch-zero DEG | --zero-phase P) [--sign -1]
    .venv/bin/python scripts/hwprep.py bno055-replay BENCH.csv (--pitch-zero DEG | --zero-phase P) [--controller v2] [--reset-after-latch]
                     # provisional BNO055 mapping -> imu_stream file / motor-disabled replay through the causal checks
    .venv/bin/python scripts/hwprep.py uart-replay UART.csv (--pitch-zero DEG | --zero-phase P) [--assume-wheel-at-rest]
                     [--reset-after-latch] [--out DIR]  # UART recording -> six PPO v2 inputs -> v2 -> gate (motor
                     # disabled, offline); --out writes the #71 Layer B and command-log files
    .venv/bin/python scripts/hwprep.py motor-off IMU.csv --controller lqr_tuned [--out LOG.csv]   # #83 / #84
    .venv/bin/python scripts/hwprep.py direction --controller v2 [--positive-lean right]          # #84
    .venv/bin/python scripts/hwprep.py timing TRIALS.csv         # #87
    .venv/bin/python scripts/hwprep.py motor-data RUN.csv ...    # #86 success criteria for the motor runs
    .venv/bin/python scripts/hwprep.py check-65 MANIFEST.toml [--result DIR]      # #65 success criteria
    .venv/bin/python scripts/hwprep.py calibrate MANIFEST.toml --out DIR          # #65 / #88 (new folder only)
    .venv/bin/python scripts/hwprep.py balance LOG.csv ... [--report R.md] [--reported-73 F.csv]  # #90-#92
    .venv/bin/python scripts/hwprep.py schema | export-v2 [--out DIR] | bench | preserve          # #66

Every file must follow hwprep/contracts.py. Results on synthetic files test the software, not the hardware.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from hwprep import acceptance, balance, calibration, contracts, controller_io as C, dataio, imu, inference, synthetic, timing  # noqa: E402

CFG = tomllib.load(open(HERE / "configs" / "hwprep_v0.toml", "rb"))


def _load(path, contract=None):
    ds = dataio.load(path, contract)
    for w in ds.warnings:
        print("warning:", w, file=sys.stderr)
    if ds.errors:
        raise SystemExit(f"{path}: invalid file:\n  " + "\n  ".join(ds.errors))
    return ds


def _print(obj):
    print(json.dumps(obj, indent=1, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("synthetic"); a.add_argument("dir")
    a = sp.add_parser("contracts"); a.add_argument("--write", action="store_true")
    a = sp.add_parser("imu"); a.add_argument("stream"); a.add_argument("--known"); a.add_argument("--sweep")
    a = sp.add_parser("imu-bench"); a.add_argument("files", nargs="+"); a.add_argument("--json", action="store_true")
    for name in ("bno055-convert", "bno055-replay", "uart-replay"):
        a = sp.add_parser(name); a.add_argument("bench")
        z = a.add_mutually_exclusive_group(required=True)
        z.add_argument("--pitch-zero", type=float, help="sensor pitch (deg) when upright, measured for this setup")
        z.add_argument("--zero-phase", help="use the median clean pitch of this phase (bench zero only)")
        a.add_argument("--sign", type=int, default=1, choices=(1, -1), help="+1 right lean positive; -1 flips both")
        a.add_argument("--json", action="store_true")
        if name == "bno055-convert":
            a.add_argument("--out", required=True)
        else:
            a.add_argument("--controller", default="v2"); a.add_argument("--seed", type=int, default=2)
            a.add_argument("--reset-after-latch", action="store_true", help="offline analysis only")
        if name == "uart-replay":
            a.add_argument("--assume-wheel-at-rest", action="store_true",
                           help="motor-off replay only: use an ASSUMED 0 rad/s (no encoder exists yet)")
            a.add_argument("--out", help="new folder for the #71 Layer B (imu_stream v1) and command_log files")
    a = sp.add_parser("motor-off"); a.add_argument("imu"); a.add_argument("--controller", default="lqr_tuned")
    a.add_argument("--seed", type=int, default=0); a.add_argument("--out")
    a = sp.add_parser("direction"); a.add_argument("--controller", default="lqr_tuned"); a.add_argument("--seed", type=int, default=0)
    a.add_argument("--positive-lean", default="right", choices=["right", "left"])
    a = sp.add_parser("timing"); a.add_argument("trials")
    a = sp.add_parser("motor-data"); a.add_argument("runs", nargs="+"); a.add_argument("--json", action="store_true")
    a = sp.add_parser("check-65"); a.add_argument("manifest"); a.add_argument("--result"); a.add_argument("--json", action="store_true")
    a = sp.add_parser("calibrate"); a.add_argument("manifest"); a.add_argument("--out", required=True)
    a = sp.add_parser("balance"); a.add_argument("logs", nargs="+"); a.add_argument("--report"); a.add_argument("--reported-73")
    sp.add_parser("schema"); sp.add_parser("bench"); sp.add_parser("preserve")
    a = sp.add_parser("export-v2"); a.add_argument("--out", default=str(inference.EXPORT_DIR))
    args = ap.parse_args(argv)

    if args.cmd == "synthetic":
        d = Path(args.dir)
        files = {k: str(v) for k, v in synthetic.all_imu(d / "imu").items()}
        files["calibration_manifest"] = str(synthetic.calibration_manifest(d / "calibration",
                                                                           measured={"I_m": (1.0e-5, "kg m^2"), "N": (1.0, "-")}))
        files["timing"] = str(synthetic.timing_trials(d / "timing" / "timing_trials.csv"))
        files["balance"] = [str(p) for p in list(synthetic.crafted_trials(d / "balance").values())
                            + synthetic.simulated_trials(d / "balance", "lqr_tuned", 5, 10)
                            + synthetic.simulated_trials(d / "balance", "v2", 5, 20)]
        _print({"label": synthetic.SYNTHETIC_LABEL, "files": files})
    elif args.cmd == "contracts":
        md = contracts.markdown()
        if args.write:
            (HERE / "docs" / "data_contracts_v0.md").write_text(md)
            print("wrote docs/data_contracts_v0.md")
        else:
            print(md)
    elif args.cmd == "imu":
        ds = _load(args.stream, "imu_stream")
        out = {"stream_81": imu.stream_report(ds, CFG), "static_noise": imu.static_noise(ds), "synthetic": ds.synthetic}
        if args.known:
            out["tilt_accuracy_82"] = imu.tilt_accuracy(_load(args.known, "imu_known_angles"), CFG)
        if args.sweep:
            out["lean_rate_82"] = imu.rate_consistency(_load(args.sweep, "imu_sweep"), CFG)
        _print(out)
    elif args.cmd == "imu-bench":
        reps = [imu.bench_report(f, CFG) for f in args.files]
        if args.json:
            _print(reps)
        else:
            print("\n".join(line for r in reps for line in imu.bench_summary(r)))
    elif args.cmd == "uart-replay":
        from hwprep import bno055, uart_link
        zero = args.pitch_zero if args.pitch_zero is not None else bno055.zero_from_phase(args.bench, args.zero_phase, CFG)
        mapping = bno055.Bno055Mapping(zero, args.sign)
        ctrl, spec = C.load_controller(args.controller, args.seed)
        wheel = uart_link.AssumedWheelAtRest() if args.assume_wheel_at_rest else uart_link.UnavailableWheel()
        res = uart_link.replay_recording(args.bench, mapping, CFG, ctrl, spec, wheel, args.reset_after_latch,
                                         out_dir=args.out, controller_name=f"{args.controller} seed {args.seed}")
        res["controller"] = f"{args.controller} seed {args.seed} (simulation-only model, motor disabled)"
        if args.json:
            _print(res)
        else:
            for k, v in res.items():
                print(f"{k}: {v}")
            print("OFFLINE replay of a bench recording, PROVISIONAL mapping. Not live hardware validation. Motor disabled.")
    elif args.cmd in ("bno055-convert", "bno055-replay"):
        from hwprep import bno055
        zero = args.pitch_zero if args.pitch_zero is not None else bno055.zero_from_phase(args.bench, args.zero_phase, CFG)
        mapping = bno055.Bno055Mapping(zero, args.sign)
        if args.cmd == "bno055-convert":
            res = bno055.convert_bench_file(args.bench, mapping, CFG, args.out)
            res = {k: v for k, v in res.items() if k != "meta"} | {"mapping": mapping.metadata()}
        else:
            ctrl, spec = C.load_controller(args.controller, args.seed)
            res = bno055.replay_bench(args.bench, mapping, CFG, ctrl, spec, args.reset_after_latch)
            res["controller"] = f"{args.controller} seed {args.seed} (simulation-only model, motor disabled)"
        if args.json:
            _print(res)
        else:
            for k, v in res.items():
                print(f"{k}: {v}")
            print("PROVISIONAL bench mapping; not a verified bicycle-frame measurement. Motor disabled.")
    elif args.cmd == "motor-off":
        ds = _load(args.imu)
        ctrl, spec = C.load_controller(args.controller, args.seed)
        gate = C.CommandGate(CFG["command"]["limit"], CFG["command"]["rate_limit_per_step"], spec.history)
        log = C.motor_off_run(ds, ctrl, spec, gate, CFG)
        rep = {"controller": args.controller, "motor_enabled": False, "synthetic_input": ds.synthetic,
               "commands_83": C.command_report(log, gate.limit, CFG["command"]["test_angles_deg"]),
               "direction_84": C.direction_from_log(log)}
        if args.out:
            cols = {k: v for k, v in log.items() if k != "latch_reasons"}
            dataio.write(args.out, "command_log", cols, {
                "synthetic": ds.synthetic, "source": f"hwprep motor-off from {Path(args.imu).name}", "date": "",
                "clock": ds.meta.get("clock", "monotonic"), "controller": args.controller,
                "command_limit": gate.limit, "rate_limit_per_step": gate.rate_limit, "motor_enabled": False},
                units={"theta": "deg", "theta_dot": "deg_s"})
            rep["log"] = args.out
        _print(rep)
    elif args.cmd == "direction":
        ctrl, spec = C.load_controller(args.controller, args.seed)
        print(C.expected_direction_table(args.positive_lean), "\n")
        _print(C.direction_check(ctrl, spec, CFG["command"]["test_angles_deg"]))
    elif args.cmd == "timing":
        _print(timing.trials_report(_load(args.trials, "timing_trials")))
    elif args.cmd in ("motor-data", "check-65"):
        res = (acceptance.check_motor_runs(args.runs) if args.cmd == "motor-data"
               else acceptance.check_65(args.manifest, args.result))
        if args.json:
            _print(res)
        else:
            if args.cmd == "motor-data":
                for r in res["runs"]:
                    print(f"  {r['file']}: " + ("; ".join(r["errors"]) if r["errors"] else
                          f"{r.get('rate_hz', float('nan')):.0f} Hz, {r.get('duration_s', 0):.1f} s, "
                          f"forward {'yes' if r.get('positive') else 'no'}, backward {'yes' if r.get('negative') else 'no'}"))
            print("\n".join(acceptance.summary_lines(res)))
            if res.get("note"):
                print(res["note"])
            if args.cmd == "check-65":
                print(res["status"])
        raise SystemExit(0 if res.get("pass_86", res.get("pass_65")) else 1)
    elif args.cmd == "calibrate":
        rep = calibration.run_pipeline(args.manifest, args.out)
        _print({k: rep[k] for k in ("label", "split", "status", "validation_errors")} | {"out": args.out})
    elif args.cmd == "balance":
        trials = [balance.trial_metrics(_load(p, "balance_log"), CFG) for p in args.logs]
        comp = balance.compare(trials, CFG)
        if args.reported_73:
            with open(args.reported_73) as fh:
                comp["cross_check_73"] = balance.cross_check_73(trials, {r["trial_id"]: r["longest_s"] for r in csv.DictReader(fh)})
        if args.report:
            Path(args.report).write_text(balance.report_md(comp, trials))
        _print(comp)
    elif args.cmd == "schema":
        _print(inference.observation_schemas())
    elif args.cmd == "export-v2":
        _print(inference.export_v2(args.out))
    elif args.cmd == "bench":
        _print(inference.benchmark())
    elif args.cmd == "preserve":
        _print(inference.preservation_check())


if __name__ == "__main__":
    main()
