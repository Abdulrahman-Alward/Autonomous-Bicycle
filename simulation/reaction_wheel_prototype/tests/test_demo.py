"""D: the demo script writes labelled outputs and refuses the regression-only parameter set."""
import pytest

import run_demo


def test_D1_demo_writes_labelled_csv_and_png(tmp_path, capsys):
    run_demo.main(["--scenario", "P1_fall_no_control", "--out", str(tmp_path)])
    csv = (tmp_path / "P1_fall_no_control.csv").read_text()
    assert (tmp_path / "P1_fall_no_control.png").stat().st_size > 10_000
    assert "SIMULATION, not measured data" in csv and "ILLUSTRATIVE PARAMETERS" in csv
    assert "ILLUSTRATIVE" in capsys.readouterr().out


def test_D2_demo_refuses_regression_parameters(tmp_path):
    with pytest.raises(SystemExit):
        run_demo.main(["--params", "bicycle_v25.toml", "--out", str(tmp_path)])
    assert not any(tmp_path.iterdir())
