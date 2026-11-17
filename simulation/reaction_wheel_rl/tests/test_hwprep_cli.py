"""Smoke test of scripts/hwprep.py on SYNTHETIC files (the commands that will be run when real data arrives)."""
import importlib.util
import json
from pathlib import Path

import pytest

from hwprep import dataio, synthetic as S

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hwprep_cli", ROOT / "scripts" / "hwprep.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def _run(capsys, *argv):
    cli.main(list(argv))
    return json.loads(capsys.readouterr().out)


def test_cli_imu_timing_balance(tmp_path, capsys):
    f = S.all_imu(tmp_path / "imu")
    out = _run(capsys, "imu", str(f["stream"]), "--known", str(f["known"]), "--sweep", str(f["sweep_unit_error"]))
    assert out["stream_81"]["criteria"]["pass_81"] and out["tilt_accuracy_82"]["pass_82"]
    assert not out["lean_rate_82"]["pass"] and out["synthetic"]
    t = _run(capsys, "timing", str(S.timing_trials(tmp_path / "t.csv")))
    assert t["pass_87"]
    b = [str(p) for p in S.crafted_trials(tmp_path / "bal").values()]
    rep = tmp_path / "r.md"
    comp = _run(capsys, "balance", *b, "--report", str(rep))
    assert comp["controllers"]["lqr_tuned"]["trials"] == 3 and "SYNTHETIC" in rep.read_text()


def test_cli_motor_off_writes_a_valid_command_log(tmp_path, capsys):
    f = S.imu_sweep(tmp_path / "sweep.csv")
    out = _run(capsys, "motor-off", str(f), "--controller", "lqr_tuned", "--out", str(tmp_path / "log.csv"))
    assert out["commands_83"]["pass_83"] and out["direction_84"]["pass_84"] and out["motor_enabled"] is False
    ds = dataio.load(tmp_path / "log.csv")
    assert ds.ok and ds.contract.name == "command_log" and (ds["actuated"] == 0).all()


def test_cli_rejects_invalid_files(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("t_s,theta_deg\n0,0\n")
    with pytest.raises(SystemExit):
        cli.main(["imu", str(p)])
    with pytest.raises(ValueError, match="unknown data contract"):
        dataio.load(p)
