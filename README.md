# dysonring

**Kardashev-scale megastructure physics & engineering simulator — Dyson swarms, Matrioshka brains, O'Neill cylinders, orbital rings, space elevators and statite sunshades.**

CPU-only, pure Python + NumPy + Pillow, MIT licensed.

![dysonring demo — a Dyson swarm assembling ring-by-ring around the Sun, then an O'Neill cylinder rotating at 0.47 RPM](docs/demo.gif)

## What it simulates

- **Dyson swarm / Matrioshka brain** — solar flux `I(r) = L☉ / (4π r²)`, collector count, captured power (GW → YW), the **Kardashev index** `K = (log₁₀ P[W] − 6) / 10`, the Mercury-mass disassembly budget, and multi-shell blackbody radiator temperatures from Stefan–Boltzmann (both faces radiating). The Landauer limit `P / (k_B T ln 2)` gives the compute ceiling of each cascade shell.
- **O'Neill cylinder** — centrifugal artificial gravity `g = ω² R`, rim speed `v = ω R`, RPM comfort envelope (≤ 2 RPM comfortable), the Coriolis ball-drop arc integrated in the rotating frame (centrifugal + Coriolis), and thin-shell hoop stress `σθ = ρ v²` against carbon-fibre / graphene strength.
- **Orbital ring** — super-orbital active rotor speed `v_r = v_orb √(1 + load)` versus orbital speed, skyhook tether stress `σ ≈ ρ g L`, and the launch Δv saved by riding the ring instead of a rocket.
- **Mars space elevator** — areostationary radius from Mars' sidereal day, the effective-potential rise from Pavonis Mons to areostationary orbit, the tether taper ratio `exp(ΔΦ / (σ/ρ))` for Zylon, Kevlar and graphene, peak tether tension and payload Δv savings.
- **Statite sunshade** — radiation-pressure lightness `β`, shade area needed to trim 1.8 % of Earth's insolation, and the swarm mass at 1.5 g/m².

## Megastructure presets

| Preset | Megastructure | Headline result |
|---|---|---|
| `mercury-dyson-swarm` | Inclined rings of golden collectors at 0.387 AU, 5 % coverage | 19.1 YW · K ≈ 1.93 |
| `oneill-cylinder-1g` | 4 km radius × 32 km cylinder, 3 land strips + 3 window strips | 0.473 RPM · 1.00 g · hoop 0.071 GPa |
| `orbital-ring-earth` | LEO active ring at 160 km with 6 skyhook towers | rotor 9.88 km/s vs orbit 7.81 km/s |
| `mars-space-elevator` | Areostationary Zylon tether anchored at Pavonis Mons | taper ≈ 12.9 · Δv saved ≈ 4.0 km/s |
| `statite-sunshade-l1` | Sail swarm parked sunward of Sun–Earth L1 | −1.8 % insolation · β ≈ 0.97 |
| `matrioska-brain-shells` | Nested shells 1,200 K → 420 K → 120 K → 18 K | K ≈ 2.06 · 2.2×10⁴⁸ ops/s at 18 K |

![All six megastructures](docs/proof-sheet.png)

## Install

```bash
pip install .
```

## CLI

```bash
dysonring list
dysonring render --preset mercury-dyson-swarm -o swarm.png
dysonring render --preset oneill-cylinder-1g --rpm 0.8 -o cylinder.png
dysonring analyze --preset mars-space-elevator --curves -o elevator.json
dysonring sheet -o docs/proof-sheet.png
dysonring demo -o docs/demo.gif
dysonring studio --port 8765
```

`render` and `analyze` accept `--coverage` (%), `--radius` (km), `--rpm` and `--strength` (GPa) overrides.

## Studio

`dysonring studio` serves a dark local web UI at `http://127.0.0.1:8765` with a preset selector and sliders for swarm coverage (%), radius (km), rotation RPM and material strength (GPa), plus one-click PNG and JSON export.

## Python API

```python
from dysonring import analyze, telemetry

a = analyze("oneill-cylinder-1g")
t = telemetry(a)
print(t["rpm"], t["artificial_gravity_g"], t["hoop_stress_gpa"])

brain = analyze("matrioska-brain-shells")
for shell in brain.metrics["shells"]:
    print(shell["temperature_k"], shell["radius_au"], shell["landauer_ops_s"])
```

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

## License

MIT © 2026 proofgauge
