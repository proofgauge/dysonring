import json
import math

import numpy as np
import pytest

from dysonring.cli import main
from dysonring.megastructure import G0, L_SUN, R_EARTH
from dysonring.presets import analysis_json, analyze


def point(key, **kwargs):
    data = analysis_json(analyze(key, **kwargs))
    curves = data["curves"]
    i = curves["marker_index"]
    assert np.all(np.diff(curves["x"]) > 0)
    assert curves["x"][i] == curves["marker"]
    return data, {k: v[i] for k, v in curves.items() if isinstance(v, list)}


@pytest.mark.parametrize("coverage", [0.01, 1.8, 7.25, 24])
def test_shade_area_and_mass_conserve_intercepted_power(coverage):
    data, values = point("statite-sunshade-l1", coverage_pct=coverage)
    flux = data["solar_flux_w_m2"]
    intercept = L_SUN * (R_EARTH / (2 * 1.495978707e11)) ** 2 * coverage / 100
    area = intercept / flux
    assert values["x"] == coverage
    assert values["Shade area (million km²)"] == pytest.approx(area / 1e12)
    assert values["Swarm mass (Mt)"] == pytest.approx(area * 0.0015 / 1e9)
    assert data["shade_area_km2"] == pytest.approx(area / 1e6)
    assert data["mass_kg"] == pytest.approx(area * 0.0015)


def test_exact_operating_points():
    data, values = point("oneill-cylinder-1g", radius_km=3, rpm=0.73)
    speed = 3000 * 2 * math.pi * 0.73 / 60
    assert values["Spin gravity (g)"] == pytest.approx(speed**2 / (3000 * G0))
    assert values["Rim speed (m/s)"] == pytest.approx(speed)
    data, values = point("orbital-ring-earth", radius_km=2200)
    assert values["x"] == 2200 and "2200" in data["title"]
    assert values["Orbital speed (km/s)"] == pytest.approx(data["orbital_speed_km_s"])
    data, values = point("mars-space-elevator")
    assert values["Taper profile A/A_surface"] == pytest.approx(data["taper_ratio"])
    assert values["Tether tension (GPa)"] == pytest.approx(data["peak_tension_gpa"])


def test_sub_percent_coverage_is_not_raised_to_preset_floor():
    data, values = point("mercury-dyson-swarm", coverage_pct=0.005)
    assert values["Captured power (YW)"] == pytest.approx(0.00005 * L_SUN / 1e24)
    shells = analyze("matrioska-brain-shells", coverage_pct=0.5)
    assert shells.power_w == pytest.approx(0.005 * L_SUN)


@pytest.mark.parametrize("preset,flag,value", [
    ("mercury-dyson-swarm", "coverage", "0"),
    ("matrioska-brain-shells", "coverage", "101"),
    ("oneill-cylinder-1g", "strength", "-1"),
    ("mars-space-elevator", "strength", "0.001"),
    ("oneill-cylinder-1g", "rpm", "1e180"),
])
def test_unsafe_numeric_inputs_leave_prior_file(tmp_path, preset, flag, value):
    path = tmp_path / "prior.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["analyze", "--preset", preset, "--" + flag, value, "-o", str(path)])
    assert exc.value.code == 2
    assert json.loads(path.read_text(encoding="utf-8")) == {}
