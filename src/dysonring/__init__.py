"""dysonring: Kardashev-scale megastructure physics & engineering simulator."""

from .megastructure import (
    MATERIALS,
    artificial_gravity,
    blackbody_shell_temperature,
    coriolis_drop,
    hoop_stress,
    kardashev_index,
    landauer_ops,
    matrioshka_cascade,
    solar_flux,
    spin_rate,
    taper_ratio,
)
from .presets import (
    PRESET_KEYS,
    PRESET_LIST,
    Analysis,
    Preset,
    analysis_json,
    analyze,
    get_preset,
    list_presets,
    telemetry,
)

__version__ = "1.0.0"
__all__ = [
    "MATERIALS", "PRESET_KEYS", "PRESET_LIST", "Analysis", "Preset", "analysis_json", "analyze",
    "artificial_gravity", "blackbody_shell_temperature", "coriolis_drop", "get_preset", "hoop_stress",
    "kardashev_index", "landauer_ops", "list_presets", "matrioshka_cascade", "solar_flux", "spin_rate",
    "taper_ratio", "telemetry",
]
