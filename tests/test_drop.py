import json
import math

import numpy as np
import pytest

from dysonring.cli import main
from dysonring.megastructure import coriolis_drop
from dysonring.presets import analysis_json, analyze


@pytest.mark.parametrize("omega", [.05, -.05, .3])
@pytest.mark.parametrize("height", [0, 1, 2400, 3930])
def test_transform_back_to_straight_inertial_motion(omega, height):
    result = coriolis_drop(omega, 4000, height, n=101)
    x, y = result["path"].T
    phi = result["times_s"] * omega
    np.testing.assert_allclose(x*np.cos(phi) - y*np.sin(phi), (4000-height)*phi, atol=1e-10)
    np.testing.assert_allclose(x*np.sin(phi) + y*np.cos(phi), height-4000, atol=1e-10)
    assert math.hypot(x[-1], y[-1]) == pytest.approx(4000, abs=1e-10)
    assert result["impact_speed_m_s"] == pytest.approx(abs(omega * (4000-height) * phi[-1]))
    assert result["deflection_m"] == pytest.approx(4000 * (math.atan(phi[-1]) - phi[-1]))


@pytest.mark.parametrize("r", [.5, 1, 2.4, 4, 20])
def test_radius_override_preserves_release_fraction(r):
    data = analysis_json(analyze("oneill-cylinder-1g", radius_km=r, rpm=5))
    assert data["drop_height_m"] == pytest.approx(.6 * r * 1000)
    assert data["curves"]["x"][-1] >= 5
    assert math.hypot(*data["drop"]["xy_m"][-1]) == pytest.approx(r*1000)
    assert data["drop"]["times_s"][-1] == data["drop_time_s"]
    assert analyze("oneill-cylinder-1g").metrics["drop_height_m"] == 2400


@pytest.mark.parametrize("h", [-1, 100, math.inf, math.nan])
def test_invalid_release(h):
    with pytest.raises(ValueError):
        coriolis_drop(.1, 100, h)


def test_cli_path(capsys):
    assert main(["analyze", "--preset", "oneill-cylinder-1g", "--radius", "1", "--curves"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["drop_time_s"] == pytest.approx(23.13765355)
    assert len(data["drop"]["xy_m"]) == len(data["drop"]["times_s"]) == 60


def test_small_drop_retains_signed_lag():
    drop = coriolis_drop(.001, 1e8, 1e-5, n=2)
    assert drop["deflection_m"] == pytest.approx(-2/3 * 1e-5 * math.sqrt(2e-13), rel=1e-10, abs=0)
