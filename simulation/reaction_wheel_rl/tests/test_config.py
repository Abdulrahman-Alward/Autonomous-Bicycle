import pytest

import rwrl


def test_default_config_is_labelled_illustrative():
    cfg = rwrl.load_config()
    assert cfg["meta"]["status"] == "illustrative"
    assert cfg["sim"]["mode"] == "voltage" and cfg["sim"]["dt"] == 0.01 and cfg["actuator"]["delay_steps"] == 1


def test_invalid_configs_rejected():
    with pytest.raises(KeyError):
        rwrl.load_config(overrides={"sensors": {"no_such_key": 1}})
    with pytest.raises(ValueError, match="action_history"):
        rwrl.load_config(overrides={"actuator": {"delay_steps_max": 3}})
    with pytest.raises(ValueError):
        rwrl.load_config(overrides={"sim": {"mode": "current"}})


def test_regression_parameter_set_refused():
    with pytest.raises(ValueError, match="regression"):
        rwrl.ReactionWheelBalanceEnv(overrides={"sim": {"params": "bicycle_v25.toml"}})
