"""Megastructure physics core: Dyson swarms, Matrioshka brains, O'Neill cylinders, orbital rings and space elevators."""

from __future__ import annotations

import math

import numpy as np

# --- constants (SI) -------------------------------------------------------------------
L_SUN = 3.828e26  # W
AU = 1.495978707e11  # m
SIGMA_SB = 5.670374419e-8  # W m^-2 K^-4
K_B = 1.380649e-23  # J/K
G0 = 9.80665  # m/s^2
M_MERCURY = 3.3011e23  # kg
G_EARTH = 3.986004418e14  # m^3/s^2
R_EARTH = 6.371e6  # m
G_MARS = 4.282837e13  # m^3/s^2
R_MARS = 3.3895e6  # m
MARS_DAY = 88642.66  # s (sidereal)
G_MARS_SURF = 3.721  # m/s^2
R_SUN = 6.957e8  # m
L1_SUN_EARTH_FRACTION = 0.01001  # L1 distance from Earth in AU (approx)

MATERIALS: dict[str, tuple[float, float]] = {
    # name: (tensile strength Pa, density kg/m^3)
    "steel": (2.0e9, 7900.0),
    "kevlar": (3.6e9, 1440.0),
    "zylon": (5.8e9, 1560.0),
    "carbon-fiber": (7.0e9, 1800.0),
    "cnt": (60.0e9, 1300.0),
    "graphene": (130.0e9, 2260.0),
}


def specific_strength(material: str) -> float:
    s, rho = MATERIALS[material]
    return s / rho


# --- Kardashev / Dyson ----------------------------------------------------------------
def kardashev_index(power_w: float) -> float:
    """K = (log10 P[W] - 6) / 10 (Sagan's interpolation)."""
    return (math.log10(power_w) - 6.0) / 10.0


def solar_flux(r_m: float) -> float:
    """Solar irradiance I(r) = L_sun / (4 pi r^2) in W/m^2."""
    return L_SUN / (4.0 * math.pi * r_m * r_m)


def shell_area(r_m: float) -> float:
    return 4.0 * math.pi * r_m * r_m


def collector_count(r_m: float, coverage: float, collector_area_m2: float) -> float:
    return coverage * shell_area(r_m) / collector_area_m2


def swarm_mass_kg(r_m: float, coverage: float, areal_density_kg_m2: float) -> float:
    return coverage * shell_area(r_m) * areal_density_kg_m2


def format_power(p_w: float) -> str:
    for scale, unit in ((1e24, "YW"), (1e15, "PW"), (1e12, "TW"), (1e9, "GW"), (1e6, "MW")):
        if p_w >= scale:
            return f"{p_w / scale:,.2f} {unit}"
    return f"{p_w:,.0f} W"


def blackbody_shell_temperature(power_w: float, r_m: float, emissivity: float = 1.0) -> float:
    """Radiator temperature of a spherical shell re-radiating power_w from both faces."""
    area = 2.0 * shell_area(r_m)
    return (power_w / (emissivity * SIGMA_SB * area)) ** 0.25


def shell_radius_for_temperature(power_w: float, t_k: float, emissivity: float = 1.0) -> float:
    area = power_w / (emissivity * SIGMA_SB * t_k**4)
    return math.sqrt(area / (8.0 * math.pi))


def landauer_ops(power_w: float, t_k: float) -> float:
    """Max irreversible bit operations per second at temperature T: P / (k_B T ln 2)."""
    return power_w / (K_B * t_k * math.log(2.0))


def matrioshka_cascade(power_w: float, temps_k: tuple[float, ...]) -> list[dict]:
    shells = []
    for i, t in enumerate(temps_k):
        r = shell_radius_for_temperature(power_w, t)
        shells.append({
            "index": i + 1,
            "temperature_k": t,
            "radius_m": r,
            "radius_au": r / AU,
            "landauer_ops_s": landauer_ops(power_w, t),
        })
    return shells


# --- O'Neill cylinder -------------------------------------------------------------------
def spin_rate(radius_m: float, gravity_g: float) -> float:
    """Angular velocity omega = sqrt(g / R) in rad/s."""
    return math.sqrt(gravity_g * G0 / radius_m)


def artificial_gravity(omega: float, radius_m: float) -> float:
    """Centrifugal gravity g = omega^2 R (m/s^2)."""
    return omega * omega * radius_m


def rpm_from_omega(omega: float) -> float:
    return omega * 60.0 / (2.0 * math.pi)


def rim_speed(omega: float, radius_m: float) -> float:
    return omega * radius_m


def hoop_stress(density: float, rim_speed_m_s: float) -> float:
    """Thin-wall hoop stress sigma = rho v^2 (Pa)."""
    return density * rim_speed_m_s * rim_speed_m_s


def rpm_comfort(rpm: float) -> str:
    if rpm <= 2.0:
        return "COMFORTABLE"
    if rpm <= 3.0:
        return "ADAPTABLE"
    return "NAUSEA RISK"


def coriolis_drop(omega: float, radius_m: float, drop_m: float, n: int = 60) -> dict:
    """Ball released from rest (co-rotating) at height drop_m above the inner floor.

    The inertial trajectory is (omega * r0 * t, -r0). Sample that line up
    to its exact intersection with the cylinder and transform back into the
    rotating frame. Deflection is a signed arc, including complete turns.
    """
    if not all(math.isfinite(v) for v in (omega, radius_m, drop_m)):
        raise ValueError("rotation, radius and height must be finite")
    if omega == 0 or not 0 <= drop_m < radius_m or n < 2:
        raise ValueError("need rotation, 0 <= drop_m < radius_m and at least two samples")
    r0 = radius_m - drop_m
    chord = math.sqrt(drop_m * (2 * radius_m - drop_m))
    time_s = chord / (abs(omega) * r0)
    times = np.linspace(0, time_s, n)
    u = omega * times
    lag = np.arctan(u) - u
    # Avoid subtracting nearly equal angles for a small drop.
    small = np.abs(u) < 1e-3
    x = u[small]
    lag[small] = x**3 * (-1/3 + x*x * (1/5 - x*x / 7))
    radius = r0 * np.hypot(1, u)
    path = np.column_stack((radius * np.sin(lag), -radius * np.cos(lag)))
    return {
        "path": path,
        "times_s": times,
        "time_s": time_s,
        "deflection_m": float(radius_m * lag[-1]),
        "impact_speed_m_s": abs(omega) * chord,
    }


def coriolis_deflection_approx(omega: float, radius_m: float, drop_m: float) -> float:
    """Small-drop approximation: lateral deflection = (2/3) omega h sqrt(2h/g)."""
    g = omega * omega * radius_m
    return (2.0 / 3.0) * omega * drop_m * math.sqrt(2.0 * drop_m / g)


def cylinder_mass_kg(radius_m: float, length_m: float, areal_density: float) -> float:
    area = 2.0 * math.pi * radius_m * length_m + 2.0 * math.pi * radius_m**2
    return area * areal_density


# --- orbital ring & space elevator -------------------------------------------------------
def orbital_speed(gm: float, r_m: float) -> float:
    return math.sqrt(gm / r_m)


def ring_rotor_speed(gm: float, r_m: float, load_ratio: float) -> float:
    """Rotor speed supporting its own centripetal requirement plus suspended load: v = v_orb sqrt(1 + load)."""
    return orbital_speed(gm, r_m) * math.sqrt(1.0 + load_ratio)


def taper_ratio(delta_potential: float, strength_pa: float, density: float) -> float:
    """Cross-section taper A_max/A_min = exp(dPhi / (sigma/rho))."""
    return math.exp(delta_potential / (strength_pa / density))


def areostationary_radius() -> float:
    omega = 2.0 * math.pi / MARS_DAY
    return (G_MARS / omega**2) ** (1.0 / 3.0)


def elevator_potential_rise(gm: float, r_surface: float, r_sync: float, omega: float) -> float:
    """Effective potential difference surface -> synchronous orbit (J/kg), including centrifugal term."""
    def phi(r):
        return -gm / r - 0.5 * omega * omega * r * r

    return phi(r_sync) - phi(r_surface)


def surface_escape_speed(gm: float, r: float) -> float:
    return math.sqrt(2.0 * gm / r)


# --- statite sunshade -------------------------------------------------------------------
def statite_lightness(areal_density: float, r_m: float, reflectivity: float = 0.9) -> float:
    """Ratio of radiation-pressure force to solar gravity for a sail: beta."""
    pressure = (1.0 + reflectivity) * solar_flux(r_m) / 2.99792458e8
    g_sun = 1.32712440018e20 / r_m**2
    return pressure / (areal_density * g_sun)
