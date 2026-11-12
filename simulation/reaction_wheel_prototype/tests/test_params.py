"""P0: parameter provenance, validation, and the regression set against params_v25.m."""
import math

import numpy as np
import pytest

import rwp
from rwp.params import PARAMS_DIR, UNITS
from conftest import check


def test_P0a_every_parameter_has_status_and_source(proto, bike):
    for p in (proto, bike):
        assert set(p.status) == set(UNITS)
        assert all(p.source[k] for k in UNITS)


def test_P0b_illustrative_set_is_labelled(proto):
    assert proto.role == "prototype-illustrative"
    assert "ILLUSTRATIVE" in proto.banner and "NOT PROTOTYPE DATA" in proto.banner
    # nothing in the prototype set may claim to be measured or from a datasheet yet
    assert not {"measured", "datasheet", "CAD"} & set(proto.status.values())


def test_P0c_regression_set_never_presented_as_prototype(bike):
    assert bike.role == "regression-only"
    assert "NOT THE PROTOTYPE" in bike.banner


def test_P0d_missing_status_is_rejected(tmp_path):
    text = (PARAMS_DIR / "illustrative_v0.toml").read_text()
    bad = text.replace('status = "illustrative"\nsource = "Placeholder. Needs: prototype CAD', 'source = "Placeholder. Needs: prototype CAD', 1)
    f = tmp_path / "bad.toml"
    f.write_text(bad)
    with pytest.raises(ValueError, match="has no 'status'"):
        rwp.load(f)


def test_P0e_wrong_unit_is_rejected(tmp_path):
    text = (PARAMS_DIR / "illustrative_v0.toml").read_text().replace('unit = "deg"', 'unit = "rad"')
    f = tmp_path / "bad.toml"
    f.write_text(text)
    with pytest.raises(ValueError, match="theta_max unit"):
        rwp.load(f)


def test_P0f_prototype_role_with_illustrative_values_is_rejected(tmp_path):
    text = (PARAMS_DIR / "illustrative_v0.toml").read_text().replace(
        'role = "prototype-illustrative"', 'role = "prototype"')
    f = tmp_path / "bad.toml"
    f.write_text(text)
    with pytest.raises(ValueError, match="still illustrative"):
        rwp.load(f)


def test_P0g_physical_consistency(proto, bike):
    for p in (proto, bike):
        assert p.J_B > 0
        M = np.array([[p.a, p.b], [p.b, p.c]])
        assert np.all(np.linalg.eigvalsh(M) > 0)


def test_P0h_bicycle_set_reproduces_params_v25(bike):
    ref = bike.extra["regression_reference"]
    L = np.array(ref["links"])
    m, y, z, ixx = L[:, 0], L[:, 1] / 1000, L[:, 2] / 1000, L[:, 3]
    M = m.sum()
    check("P0h-m", "bicycle m equals link-table sum [kg]", bike.m, 1e-12, M)
    check("P0h-h", "bicycle h equals link-table CoM height [m]", bike.h, 1e-12, (m * z).sum() / M)
    check("P0h-yc", "bicycle y_c equals link-table CoM offset [m]", bike.y_c, 1e-12, (m * y).sum() / M)
    check("P0h-J", "bicycle J_pivot equals parallel-axis sum [kg m^2]", bike.J_pivot, 1e-9,
          (ixx + m * (y * y + z * z)).sum())
    q = ref["quoted"]
    check("P0h-mgh", "m g h vs schematic quote [N m/rad]", bike.mgh, 0.1, q["mgh"])
    check("P0h-Jq", "J_pivot vs schematic quote (rounded) [kg m^2]", bike.J_pivot, 0.05, q["J_ground"])
    check("P0h-tau", "motor torque limit equals #28 tau_pk [N m]", bike.tau_max, 1e-12, ref["tau_pk"])
    check("P0h-wnl", "motor no-load speed equals #28 w_nl [rad/s]", bike.w_nl, 1e-9, ref["w_nl"])
    check("P0h-lam", "unstable pole vs #28 README (3.931 1/s)", bike.lam, 5e-4, 3.931)
    assert math.isclose(bike.theta_max, math.radians(30))
