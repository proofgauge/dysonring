"""Test suite for dysonring megastructure physics, CLI, renderer and studio."""

from __future__ import annotations

import json
import math
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from PIL import Image

from dysonring import megastructure as mg
from dysonring.cli import main
from dysonring.presets import PRESET_KEYS, analysis_json, analyze, get_preset, telemetry
from dysonring.renderer import demo_frames, render_frame, render_proof_sheet
from dysonring.studio import create_server, parse_params, studio_html

EXPECTED = [
    "mercury-dyson-swarm",
    "oneill-cylinder-1g",
    "orbital-ring-earth",
    "mars-space-elevator",
    "statite-sunshade-l1",
    "matrioska-brain-shells",
]


def test_preset_keys():
    assert list(PRESET_KEYS) == EXPECTED
    with pytest.raises(KeyError):
        get_preset("nope")


def test_kardashev_scale_points():
    assert mg.kardashev_index(1e16) == pytest.approx(1.0)
    assert mg.kardashev_index(1e26) == pytest.approx(2.0)
    assert mg.kardashev_index(1e36) == pytest.approx(3.0)


def test_kardashev_monotonic_with_power():
    ks = [analyze("mercury-dyson-swarm", coverage_pct=c).kardashev for c in (1, 2, 5, 10, 50, 100)]
    assert all(b > a for a, b in zip(ks, ks[1:], strict=False))
    assert 1.8 < analyze("mercury-dyson-swarm").kardashev < 2.0


def test_solar_flux_inverse_square():
    assert mg.solar_flux(mg.AU) == pytest.approx(1361, rel=0.01)
    assert mg.solar_flux(0.5 * mg.AU) == pytest.approx(4 * mg.solar_flux(mg.AU))


def test_stefan_boltzmann_inner_hotter_than_outer():
    shells = mg.matrioshka_cascade(mg.L_SUN, (1200.0, 420.0, 120.0, 18.0))
    temps = [s["temperature_k"] for s in shells]
    radii = [s["radius_m"] for s in shells]
    assert temps == sorted(temps, reverse=True)
    assert radii == sorted(radii)
    for s in shells:
        assert mg.blackbody_shell_temperature(mg.L_SUN, s["radius_m"]) == pytest.approx(s["temperature_k"])
    a = analyze("matrioska-brain-shells")
    assert a.metrics["inner_shell_k"] > a.metrics["outer_shell_k"]
    assert a.metrics["landauer_ops_s"] > 1e42


def test_landauer_colder_allows_more_ops():
    assert mg.landauer_ops(1e20, 10) > mg.landauer_ops(1e20, 300)


def test_oneill_1g_exact_omega_squared_r():
    a = analyze("oneill-cylinder-1g")
    R = 4000.0
    omega = a.metrics["omega_rad_s"]
    assert a.metrics["artificial_gravity_m_s2"] == pytest.approx(omega**2 * R, rel=1e-12)
    assert a.metrics["artificial_gravity_g"] == pytest.approx(1.0, rel=1e-9)
    assert a.metrics["rpm"] == pytest.approx(0.473, abs=0.002)
    assert mg.artificial_gravity(mg.spin_rate(R, 1.0), R) == pytest.approx(mg.G0)


def test_oneill_rpm_override_and_hoop_stress():
    a = analyze("oneill-cylinder-1g", rpm=1.0)
    assert a.metrics["rpm"] == pytest.approx(1.0)
    assert a.metrics["artificial_gravity_g"] > 4.0
    v = a.metrics["rim_speed_m_s"]
    assert a.metrics["hoop_stress_pa"] == pytest.approx(1800.0 * v * v)
    assert mg.hoop_stress(1000.0, 10.0) == pytest.approx(1e5)


def test_coriolis_drop_matches_approximation():
    omega = mg.spin_rate(4000.0, 1.0)
    d = mg.coriolis_drop(omega, 4000.0, 200.0)
    approx = mg.coriolis_deflection_approx(omega, 4000.0, 200.0)
    assert abs(d["deflection_m"]) == pytest.approx(approx, rel=0.1)
    assert d["time_s"] == pytest.approx(math.sqrt(2 * 200 / mg.G0), rel=0.05)


def test_mars_elevator_taper_finite_for_kevlar_and_graphene():
    m = analyze("mars-space-elevator").metrics
    assert math.isfinite(m["kevlar_taper_ratio"]) and m["kevlar_taper_ratio"] > 1
    assert math.isfinite(m["graphene_taper_ratio"]) and 1 < m["graphene_taper_ratio"] < m["kevlar_taper_ratio"]
    assert 16800 < m["areostationary_altitude_km"] < 17300
    assert m["launch_delta_v_saved_km_s"] > 3.5
    assert mg.taper_ratio(0.0, 1e9, 1000) == pytest.approx(1.0)


def test_orbital_ring_rotor_faster_than_orbit():
    m = analyze("orbital-ring-earth").metrics
    assert m["rotor_speed_km_s"] > m["orbital_speed_km_s"]
    assert m["orbital_speed_km_s"] == pytest.approx(7.8, abs=0.05)
    assert analyze("orbital-ring-earth").status == "DYNAMICALLY STABLE"


def test_statite_shades_earth():
    m = analyze("statite-sunshade-l1").metrics
    assert m["insolation_reduction_pct"] == pytest.approx(1.8)
    assert 0.5 < m["lightness_beta"] < 1.5


@pytest.mark.parametrize("key", EXPECTED)
def test_all_presets_finite(key):
    a = analyze(key)
    t = telemetry(a)
    for k, v in t.items():
        if isinstance(v, float):
            assert math.isfinite(v), k
    assert np.all(np.isfinite(a.curves["left"][1]))
    assert np.all(np.isfinite(a.curves["right"][1]))
    json.dumps(analysis_json(a))


@pytest.mark.parametrize("key", EXPECTED)
def test_renderer_frames(key):
    img = render_frame(analyze(key), 480, 300)
    assert img.size == (480, 300)
    assert np.asarray(img).std() > 10


def test_proof_sheet(tmp_path):
    out = render_proof_sheet(tmp_path / "sheet.png")
    with Image.open(out) as im:
        assert im.size[0] > 2000 and im.size[1] > 1000


def test_demo_frames():
    frames = demo_frames(12)
    assert len(frames) >= 12
    assert frames[0].size == (480, 270)


def test_cli_list_analyze_render(tmp_path, capsys):
    assert main(["list"]) == 0
    assert "mercury-dyson-swarm" in capsys.readouterr().out
    assert main(["analyze", "--preset", "oneill-cylinder-1g"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["artificial_gravity_g"] == pytest.approx(1.0)
    jpath = tmp_path / "a.json"
    assert main(["analyze", "--preset", "mars-space-elevator", "--curves", "-o", str(jpath)]) == 0
    assert "curves" in json.loads(jpath.read_text())
    png = tmp_path / "r.png"
    assert main(["render", "--preset", "orbital-ring-earth", "--coverage", "3", "-o", str(png),
                 "--width", "640", "--height", "400"]) == 0
    with Image.open(png) as image:
        assert image.size == (640, 400)
    assert main(["demo", "-o", str(tmp_path / "d.gif")]) == 0
    with Image.open(tmp_path / "d.gif") as gif:
        assert gif.size == (480, 270) and gif.n_frames > 10
    assert (tmp_path / "d.gif").stat().st_size < 8_000_000


def test_studio_params_and_html():
    html = studio_html()
    for k in EXPECTED:
        assert k in html
    for ctl in ("cov", "radius", "rpm", "strength"):
        assert f'id="{ctl}"' in html
    prm = parse_params({"preset": ["oneill-cylinder-1g"], "rpm": ["999"], "strength": ["-5"]})
    assert prm["rpm"] == 10.0
    assert prm["strength_gpa"] == 0.1
    with pytest.raises(KeyError):
        parse_params({"preset": ["nope"]})


def test_studio_http_endpoints():
    server = create_server("127.0.0.1", 0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        assert b"DYSONRING STUDIO" in urllib.request.urlopen(base + "/").read()
        png = urllib.request.urlopen(base + "/api/render.png?preset=statite-sunshade-l1&cov=2").read()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        js = json.loads(urllib.request.urlopen(base + "/api/analysis.json?preset=matrioska-brain-shells").read())
        assert "curves" in js
        tel = json.loads(urllib.request.urlopen(base + "/api/analyze?preset=mercury-dyson-swarm").read())
        assert tel["kardashev_index"] > 1.5
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(base + "/api/analyze?preset=bad")
        with exc.value as response:
            assert response.code == 400
    finally:
        server.shutdown()
        server.server_close()
