"""#66 software prerequisites: observation schemas, v2 export and inference parity, the simulation-only inference
interface (motor always disabled), timing benchmark, and preservation of the frozen policies and #79/#80 evidence."""
import json
import math
from pathlib import Path

import pytest

from hwprep import controller_io as C, inference as I

ROOT = Path(__file__).resolve().parents[1]
HAVE_RUNS = (ROOT / "runs/ppo/v2_main/seed_0/selected.zip").exists()


def test_observation_schemas_and_wheel_speed_requirement():
    s = I.observation_schemas()
    assert s["v1"]["obs_dim"] == 5 and s["v2"]["obs_dim"] == 6 and s["v2"]["layout"][-1] == "sent_cmd[k-3]"
    w = s["wheel_speed_requirement"]
    assert set(w["required_by"]) == {"PPO v1", "PPO v2", "LQR/LQG"} and "UNRESOLVED" in w["status"]


@pytest.mark.skipif(not HAVE_RUNS, reason="trained policies not present")
def test_v2_export_parity_and_labels(tmp_path):
    r = I.export_v2(tmp_path / "exp", seeds=(3,))
    assert r[3]["parity_ok"] and r[3]["max_abs_diff"] <= 1e-6 and r[3]["source_unchanged"]
    if r[3]["c_header_max_abs_diff"] is not None:
        assert r[3]["c_header_max_abs_diff"] <= 1e-6
    meta = json.loads((tmp_path / "exp" / "seed_3" / "actor.json").read_text())
    assert meta["simulation_only"] is True and meta["motor_control_enabled"] is False and "DISABLED" in meta["label"]
    assert "DISABLED" in (tmp_path / "exp" / "seed_3" / "policy_weights.h").read_text().splitlines()[0]
    with pytest.raises(FileExistsError):
        I.export_v2(tmp_path / "exp", seeds=(3,))


def test_sim_only_interface_never_enables_motor():
    with pytest.raises(C.MotorEnableRefused):
        I.SimOnlyController("lqr_tuned", motor_enabled=True)
    c = I.SimOnlyController("lqr_tuned", limit=0.3, rate_limit=0.1)
    outs = [c.step(0.05, 0.0, 0.0) for _ in range(5)]
    assert all(o.actuated == 0.0 and abs(o.sent) <= 0.3 for o in outs) and outs[-1].sent == pytest.approx(0.3)
    bad = c.step(math.nan, 0.0, 0.0)
    assert bad.latched and bad.sent == 0.0 and c.step(0.01, 0.0, 0.0).sent == 0.0
    c.reset()
    assert not c.gate.latched


@pytest.mark.skipif(not HAVE_RUNS, reason="trained policies not present")
def test_benchmark_runs_and_is_labelled():
    b = I.benchmark(families=("lqr_tuned", "v2"), n=300)
    assert "development hardware" in b["note"] and b["v2"]["mean_us"] > 0 and b["lqr_tuned"]["p99_us"] > 0


@pytest.mark.skipif(not HAVE_RUNS, reason="trained policies not present")
def test_frozen_evidence_preserved():
    rep = I.preservation_check()
    assert rep["ok"] and rep["freeze_matches"] and rep["v2_selected_equals_recorded_checkpoint"]
