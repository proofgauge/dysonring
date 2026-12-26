"""Declarative table of six iconic megastructures and the analysis entry point for dysonring."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from . import megastructure as mg


@dataclass(frozen=True)
class Preset:
    key: str
    title: str
    tagline: str
    kind: str  # swarm | cylinder | ring | elevator | statite | matrioshka
    radius_km: float  # orbit radius (km) for swarm/ring/elevator/statite, cylinder radius (km)
    coverage_pct: float = 0.0  # swarm coverage / insolation shading (%)
    rpm: float = 0.0
    material: str = "carbon-fiber"
    strength_gpa: float = 7.0
    params: dict = field(default_factory=dict)


PRESET_LIST: tuple[Preset, ...] = (
    Preset(
        "mercury-dyson-swarm", "Mercury Dyson Swarm",
        "Inclined rings of golden collectors at 0.39 AU · 5% of solar output · Mercury disassembly feedstock",
        "swarm", 0.387 * mg.AU / 1e3, coverage_pct=5.0, material="carbon-fiber", strength_gpa=7.0,
        params={"rings": 9, "collector_area_m2": 1.0e6, "areal_density": 4.0e-3, "n_rings_label": "9 orbital rings"},
    ),
    Preset(
        "oneill-cylinder-1g", "O'Neill Cylinder · 1 g",
        "4 km radius · 32 km long · 0.47 RPM spin gravity · 3 land strips + 3 window strips with mirrors",
        "cylinder", 4.0, rpm=0.0, material="carbon-fiber", strength_gpa=7.0,
        params={"gravity_g": 1.0, "length_km": 32.0, "drop_m": 2400.0, "areal_density": 1.0e4},
    ),
    Preset(
        "orbital-ring-earth", "Earth Orbital Ring · 160 km",
        "Super-orbital active rotor in LEO · 6 skyhook tether towers descending into the atmosphere",
        "ring", 160.0, material="kevlar", strength_gpa=3.6,
        params={"load_ratio": 0.6, "towers": 6, "ring_mass_kg": 1.0e11},
    ),
    Preset(
        "mars-space-elevator", "Mars Space Elevator",
        "Areostationary tether (17,032 km) anchored at Pavonis Mons · counterweight · climbing capsule",
        "elevator", 0.0, material="zylon", strength_gpa=5.8,
        params={"tether_mass_kg": 2.0e8},
    ),
    Preset(
        "statite-sunshade-l1", "Statite Sunshade Swarm · L1",
        "Radiation-levitated sail swarm sunward of Sun–Earth L1 · trims 1.8% insolation for climate cooling",
        "statite", 0.0, coverage_pct=1.8, material="carbon-fiber", strength_gpa=7.0,
        params={"areal_density": 1.5e-3, "reflectivity": 0.9},
    ),
    Preset(
        "matrioska-brain-shells", "Matrioshka Brain · Thermal Cascade",
        "Nested Dyson shells 1,200 K → 420 K → 120 K → 18 K · Landauer-limit computation",
        "matrioshka", 0.0, coverage_pct=100.0, material="graphene", strength_gpa=130.0,
        params={"temps_k": (1200.0, 420.0, 120.0, 18.0), "areal_density": 1.0e-2},
    ),
)
PRESETS = {p.key: p for p in PRESET_LIST}
PRESET_KEYS = tuple(PRESETS)


def get_preset(key: str) -> Preset:
    if key not in PRESETS:
        raise KeyError(f"unknown preset: {key}")
    return PRESETS[key]


def list_presets() -> list[Preset]:
    return list(PRESET_LIST)


def with_overrides(p: Preset, coverage_pct=None, radius_km=None, rpm=None, strength_gpa=None) -> Preset:
    kw = {}
    for value in (coverage_pct, radius_km, rpm, strength_gpa):
        if value is not None and not math.isfinite(value):
            raise ValueError("overrides must be finite")
    if radius_km is not None and radius_km <= 0:
        raise ValueError("radius must be positive")
    if rpm is not None and rpm < 0:
        raise ValueError("RPM must be nonnegative")
    if coverage_pct is not None:
        kw["coverage_pct"] = float(coverage_pct)
    if radius_km is not None:
        kw["radius_km"] = float(radius_km)
        if p.kind == "cylinder":
            # Preserve the preset's fractional height, including for R < 2.4 km.
            height = p.params["drop_m"] * radius_km / p.radius_km
            kw["params"] = {**p.params, "drop_m": height}
    if rpm is not None and rpm > 0:
        kw["rpm"] = float(rpm)
    if strength_gpa is not None:
        kw["strength_gpa"] = float(strength_gpa)
    return replace(p, **kw) if kw else p


@dataclass
class Analysis:
    preset: Preset
    kind: str
    kardashev: float
    power_w: float
    peak_stress_pa: float
    shell_temp_k: float
    mass_kg: float
    status: str
    metrics: dict
    curves: dict


def _strength_pa(p: Preset) -> float:
    return p.strength_gpa * 1e9


def _swarm(p: Preset) -> Analysis:
    r = p.radius_km * 1e3
    cov = min(max(p.coverage_pct, 0.01), 100.0) / 100.0
    flux = mg.solar_flux(r)
    power = cov * mg.L_SUN
    n = mg.collector_count(r, cov, p.params["collector_area_m2"])
    mass = mg.swarm_mass_kg(r, cov, p.params["areal_density"])
    t_eq = (flux / mg.SIGMA_SB) ** 0.25  # absorber facing the Sun, radiating from one side? -> use both
    t_col = (flux / (2.0 * mg.SIGMA_SB)) ** 0.25
    k = mg.kardashev_index(power)
    covs = np.linspace(0.001, 1.0, 120)
    curves = {
        "x": covs * 100.0,
        "xlabel": "Swarm coverage (% of sky)",
        "left": ("Kardashev index K", np.array([mg.kardashev_index(c * mg.L_SUN) for c in covs])),
        "right": ("Captured power (YW)", covs * mg.L_SUN / 1e24),
        "marker": cov * 100.0,
    }
    # spin-stabilised collector film: rim speed ~0.5% of orbital speed keeps the film flat
    v_orb = mg.orbital_speed(1.32712440018e20, r)
    stress = mg.hoop_stress(mg.MATERIALS["carbon-fiber"][1], 0.005 * v_orb)
    status = "HARVESTING" if cov < 0.5 else "STELLAR ENCLOSURE"
    m = {
        "orbit_radius_au": r / mg.AU,
        "solar_flux_w_m2": flux,
        "coverage_fraction": cov,
        "collector_count": n,
        "captured_power_w": power,
        "captured_power": mg.format_power(power),
        "kardashev_index": k,
        "swarm_mass_kg": mass,
        "mercury_mass_fraction": mass / mg.M_MERCURY,
        "collector_equilibrium_k": t_col,
        "blackbody_normal_k": t_eq,
        "orbital_speed_km_s": mg.orbital_speed(1.32712440018e20, r) / 1e3,
    }
    return Analysis(p, p.kind, k, power, stress, t_col, mass, status, m, curves)


def _cylinder(p: Preset) -> Analysis:
    R = p.radius_km * 1e3
    omega = p.rpm * 2.0 * math.pi / 60.0 if p.rpm > 0 else mg.spin_rate(R, p.params["gravity_g"])
    g = mg.artificial_gravity(omega, R)
    rpm = mg.rpm_from_omega(omega)
    v = mg.rim_speed(omega, R)
    rho = mg.MATERIALS.get(p.material, (0, 1800.0))[1]
    # shell thickness sized for hoop stress: use hull density; stress = rho v^2 for a thin rotating shell
    stress = mg.hoop_stress(rho, v)
    allowable = _strength_pa(p)
    drop = mg.coriolis_drop(omega, R, p.params["drop_m"])
    mass = mg.cylinder_mass_kg(R, p.params["length_km"] * 1e3, p.params["areal_density"])
    power = 1.4e3 * (2.0 * math.pi * R * p.params["length_km"] * 1e3) * 0.5  # sunlight through windows ~ Earth insolation
    rpms = np.linspace(0.0, max(3.0, rpm * 1.1), 120)
    gs = np.array([mg.artificial_gravity(x * 2 * math.pi / 60, R) / mg.G0 for x in rpms])
    hs = np.array([mg.rim_speed(x * 2 * math.pi / 60, R) for x in rpms])
    curves = {"x": rpms, "xlabel": "Rotation rate (RPM)", "left": ("Spin gravity (g)", gs),
              "right": ("Rim speed (m/s)", hs), "marker": rpm}
    ok = stress < allowable
    status = f"{mg.rpm_comfort(rpm)} · {'SF ' + format(allowable / stress, '.0f') if ok else 'OVERSTRESS'}"
    m = {
        "radius_km": R / 1e3, "length_km": p.params["length_km"], "rpm": rpm, "omega_rad_s": omega,
        "artificial_gravity_m_s2": g, "artificial_gravity_g": g / mg.G0, "rim_speed_m_s": v,
        "hoop_stress_pa": stress, "hoop_stress_gpa": stress / 1e9, "allowable_gpa": p.strength_gpa,
        "safety_factor": allowable / stress, "drop_height_m": p.params["drop_m"],
        "coriolis_deflection_m": drop["deflection_m"],
        "coriolis_deflection_approx_m": mg.coriolis_deflection_approx(omega, R, p.params["drop_m"]),
        "drop_time_s": drop["time_s"], "habitat_mass_kg": mass, "window_solar_power_w": power,
        "comfort": mg.rpm_comfort(rpm),
    }
    m["impact_speed_m_s"] = drop["impact_speed_m_s"]
    p = replace(p, title=f"O'Neill Cylinder · {g / mg.G0:.3g} g",
                tagline=f"{p.radius_km:g} km radius · {p.params['length_km']:g} km long · {rpm:.3g} RPM")
    k = mg.kardashev_index(power)
    return Analysis(p, p.kind, k, power, stress, 294.0, mass, status, m, curves)


def _ring(p: Preset) -> Analysis:
    alt = p.radius_km * 1e3
    r = mg.R_EARTH + alt
    v_orb = mg.orbital_speed(mg.G_EARTH, r)
    load = p.params["load_ratio"]
    v_rot = mg.ring_rotor_speed(mg.G_EARTH, r, load)
    rho = mg.MATERIALS[p.material][1]
    # skyhook tether hanging from the stationary sheath down to the atmosphere: sigma ~ rho * g * L
    g_alt = mg.G_EARTH / r**2
    stress = rho * g_alt * alt * 0.97
    towers = p.params["towers"]
    power = 5.0e11  # 500 GW orbital industry / launch throughput power draw
    alts = np.linspace(80.0, 2000.0, 120)
    rr = mg.R_EARTH + alts * 1e3
    vo = np.sqrt(mg.G_EARTH / rr) / 1e3
    vr = vo * math.sqrt(1 + load)
    curves = {"x": alts, "xlabel": "Ring altitude (km)", "left": ("Orbital speed (km/s)", vo),
              "right": ("Rotor speed (km/s)", vr), "marker": alt / 1e3}
    mass = p.params["ring_mass_kg"]
    dv_save = v_orb / 1e3
    ok = stress < _strength_pa(p)
    m = {
        "altitude_km": alt / 1e3, "orbital_speed_km_s": v_orb / 1e3, "rotor_speed_km_s": v_rot / 1e3,
        "rotor_excess_km_s": (v_rot - v_orb) / 1e3, "load_ratio": load, "skyhook_towers": towers,
        "rotor_tension_gpa": stress / 1e9, "allowable_gpa": p.strength_gpa,
        "launch_delta_v_saved_km_s": dv_save, "ring_mass_kg": mass,
        "tether_length_km": alt / 1e3,
    }
    return Analysis(p, p.kind, mg.kardashev_index(power), power, stress, 250.0, mass,
                    "DYNAMICALLY STABLE" if ok else "ROTOR OVERSTRESS", m, curves)


def _elevator(p: Preset) -> Analysis:
    r_sync = mg.areostationary_radius()
    omega = 2 * math.pi / mg.MARS_DAY
    dphi = mg.elevator_potential_rise(mg.G_MARS, mg.R_MARS, r_sync, omega)
    rho = mg.MATERIALS[p.material][1]
    strength = _strength_pa(p)
    taper = mg.taper_ratio(dphi, strength, rho)
    # counterweight extends beyond sync; peak tension at synchronous altitude equals design strength
    peak = strength
    alts = np.linspace(0.0, (r_sync - mg.R_MARS) / 1e3 * 1.6, 160)
    rr = mg.R_MARS + alts * 1e3

    def phi(r):
        return -mg.G_MARS / r - 0.5 * omega * omega * r * r

    tension = np.array([strength * math.exp((phi(x) - phi(r_sync)) / (strength / rho)) for x in rr]) / 1e9
    curves = {"x": alts, "xlabel": "Altitude above Mars (km)", "left": ("Tether tension (GPa)", tension),
              "right": ("Taper profile A/A_surface", tension / tension[0]), "marker": (r_sync - mg.R_MARS) / 1e3}
    v_esc = mg.surface_escape_speed(mg.G_MARS, mg.R_MARS)
    v_low = mg.orbital_speed(mg.G_MARS, mg.R_MARS + 250e3)
    rocket_dv = v_low + 0.6e3  # gravity + drag losses
    mass = p.params["tether_mass_kg"] * taper
    power = 2.0e9
    m = {
        "areostationary_radius_km": r_sync / 1e3, "areostationary_altitude_km": (r_sync - mg.R_MARS) / 1e3,
        "potential_rise_mj_kg": dphi / 1e6, "specific_strength_mj_kg": strength / rho / 1e6,
        "taper_ratio": taper, "peak_tension_gpa": peak / 1e9, "material": p.material,
        "rocket_delta_v_to_lmo_km_s": rocket_dv / 1e3, "elevator_delta_v_km_s": 0.0,
        "launch_delta_v_saved_km_s": rocket_dv / 1e3, "escape_speed_km_s": v_esc / 1e3,
        "tether_mass_kg": mass,
        "kevlar_taper_ratio": mg.taper_ratio(dphi, *mg.MATERIALS["kevlar"]),
        "graphene_taper_ratio": mg.taper_ratio(dphi, *mg.MATERIALS["graphene"]),
    }
    status = "FEASIBLE" if taper < 20.0 else "HEAVY TAPER"
    return Analysis(p, p.kind, mg.kardashev_index(power), power, peak, 210.0, mass, status, m, curves)


def _statite(p: Preset) -> Analysis:
    shade = min(max(p.coverage_pct, 0.01), 20.0) / 100.0
    r_l1 = mg.AU * (1.0 - mg.L1_SUN_EARTH_FRACTION)
    # statites park sunward of L1 where lightness offsets the L1 offset
    r = r_l1 - 1.5e9
    area = shade * math.pi * mg.R_EARTH**2 * (r / mg.AU) ** 2
    dens = p.params["areal_density"]
    mass = area * dens
    beta = mg.statite_lightness(dens, r, p.params["reflectivity"])
    intercepted = shade * mg.L_SUN * (mg.R_EARTH / (2 * mg.AU)) ** 2
    flux = mg.solar_flux(r)
    t = ((1 - p.params["reflectivity"]) * flux / (2 * mg.SIGMA_SB)) ** 0.25
    xs = np.linspace(0.1, 5.0, 120)
    curves = {"x": xs, "xlabel": "Insolation trimmed (%)",
              "left": ("Shade area (million km²)", xs / 100 * math.pi * mg.R_EARTH**2 / 1e12),
              "right": ("Swarm mass (Mt)", xs / 100 * math.pi * mg.R_EARTH**2 * dens / 1e9),
              "marker": shade * 100}
    power = intercepted
    m = {
        "insolation_reduction_pct": shade * 100, "statite_radius_au": r / mg.AU,
        "distance_sunward_of_l1_km": 1.5e6, "shade_area_km2": area / 1e6, "areal_density_g_m2": dens * 1e3,
        "lightness_beta": beta, "swarm_mass_kg": mass, "intercepted_power_w": intercepted,
        "sail_temperature_k": t, "solar_flux_w_m2": flux,
    }
    return Analysis(p, p.kind, mg.kardashev_index(power), power, 0.0, t, mass,
                    "LEVITATED" if beta > 0.02 else "TOO HEAVY", m, curves)


def _matrioshka(p: Preset) -> Analysis:
    frac = min(max(p.coverage_pct, 1.0), 100.0) / 100.0
    power = frac * mg.L_SUN
    temps = tuple(p.params["temps_k"])
    shells = mg.matrioshka_cascade(power, temps)
    mass = sum(mg.shell_area(s["radius_m"]) * p.params["areal_density"] for s in shells)
    comp = shells[-1]["landauer_ops_s"]
    xs = np.array([s["index"] for s in shells], dtype=float)
    curves = {"x": np.linspace(1, len(shells), 4 * len(shells)), "xlabel": "Shell index (inner → outer)",
              "left": ("Shell temperature (K)", np.interp(np.linspace(1, len(shells), 4 * len(shells)), xs,
                                                        [s["temperature_k"] for s in shells])),
              "right": ("Landauer compute (log10 ops/s)", np.interp(np.linspace(1, len(shells), 4 * len(shells)), xs,
                                                                  [math.log10(s["landauer_ops_s"]) for s in shells])),
              "marker": None, "steps": shells}
    m = {
        "captured_fraction": frac, "captured_power_w": power, "captured_power": mg.format_power(power),
        "shells": shells, "inner_shell_k": temps[0], "outer_shell_k": temps[-1],
        "landauer_ops_s": comp, "landauer_inner_ops_s": shells[0]["landauer_ops_s"],
        "total_shell_mass_kg": mass, "mercury_mass_fraction": mass / mg.M_MERCURY,
        "kardashev_index": mg.kardashev_index(power),
    }
    return Analysis(p, p.kind, mg.kardashev_index(power), power, 0.0, temps[0], mass, "COMPUTING", m, curves)


_DISPATCH = {"swarm": _swarm, "cylinder": _cylinder, "ring": _ring, "elevator": _elevator,
             "statite": _statite, "matrioshka": _matrioshka}


def analyze(key: str, coverage_pct=None, radius_km=None, rpm=None, strength_gpa=None) -> Analysis:
    p = with_overrides(get_preset(key), coverage_pct, radius_km, rpm, strength_gpa)
    return _DISPATCH[p.kind](p)


def _clean(v):
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def telemetry(a: Analysis) -> dict:
    out = {"preset": a.preset.key, "title": a.preset.title, "kind": a.kind,
           "kardashev_index": a.kardashev, "power_w": a.power_w, "power": mg.format_power(a.power_w),
           "peak_stress_gpa": a.peak_stress_pa / 1e9, "shell_temp_k": a.shell_temp_k,
           "mass_kg": a.mass_kg, "status": a.status}
    out.update(_clean(a.metrics))
    return out


def analysis_json(a: Analysis) -> dict:
    out = telemetry(a)
    if a.kind == "cylinder":
        m = a.metrics
        drop = mg.coriolis_drop(m["omega_rad_s"], m["radius_km"] * 1e3, m["drop_height_m"])
        out["drop"] = {"times_s": drop["times_s"].tolist(), "xy_m": drop["path"].tolist()}
    c = a.curves
    out["curves"] = {"x": [float(x) for x in c["x"]], "xlabel": c["xlabel"],
                     c["left"][0]: [float(y) for y in c["left"][1]],
                     c["right"][0]: [float(y) for y in c["right"][1]]}
    return out
