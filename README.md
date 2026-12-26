# dysonring

**Kardashev-scale megastructure physics & engineering simulator — Dyson swarms, Matrioshka brains, O'Neill cylinders, orbital rings, space elevators and statite sunshades.**

CPU-only, pure Python + NumPy + Pillow, MIT licensed.

![dysonring demo — a Dyson swarm assembling ring-by-ring around the Sun, then an O'Neill cylinder rotating at 0.47 RPM](docs/demo.gif)

## What it simulates

- **Dyson swarm / Matrioshka brain** — solar flux `I(r) = L☉ / (4π r²)`, collector count, captured power (GW → YW), the **Kardashev index** `K = (log₁₀ P[W] − 6) / 10`, the Mercury-mass disassembly budget, and multi-shell blackbody radiator temperatures from Stefan–Boltzmann (both faces radiating). The Landauer limit `P / (k_B T ln 2)` gives the compute ceiling of each cascade shell.
- **O'Neill cylinder** — centrifugal artificial gravity `g = ω² R`, rim speed `v = ω R`, RPM comfort envelope (≤ 2 RPM comfortable), the Coriolis ball-drop arc transformed from exact inertial motion, and thin-shell hoop stress `σθ = ρ v²` against carbon-fibre / graphene strength.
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

## Match a chart to its exported values

```bash
dysonring analyze --preset statite-sunshade-l1 --coverage 1.8 --curves -o shade.json
python -m pytest tests/test_curve_markers.py
```

In each chart with a selected operating point, `curves.marker_index` is
the zero-based position of `curves.marker` in `curves.x`. Read both series
at that index. The grid includes the selected value and can extend beyond
the original range. Read the exported axis to determine the
sample count. The thermal cascade has discrete shells and no marker.

The example reports 2.20423 million km² and 3.30635 Mt. To check the
units, multiply the area in m² by the local flux in W/m² and compare
with `intercepted_power_w`. Both curves use the same projection at the
assumed distance. This is an ideal geometric estimate. The model leaves
orbital stability, deployment and climate response out of scope.

Coverage must be greater than zero and at most 100 percent. The logarithmic
power index is undefined at zero. Material strength must be positive.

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

## Check a rotating habitat drop

```bash
python -m dysonring analyze --preset oneill-cylinder-1g --radius 1 --curves -o build/drop.json
python -m pytest -q tests/test_drop.py
```

The default habitat releases a ball 2,400 m above the floor of a 4 km cylinder. A radius override keeps that 60% height fraction so the release point remains inside the habitat. At 1 km radius and automatic 1 g spin, expect a 600 m drop, 23.13765 s to contact and about 90.761 m/s of floor-relative impact speed.

The model assumes vacuum, uniform rotation and release from rest relative to the cylinder. For a release radius r and angular speed ω the inertial path is (ωrt, −r). The first floor contact satisfies (ωrt)² + r² = R². The export includes matching `drop.times_s` and rotating-frame `drop.xy_m` samples through that exact instant.

`coriolis_deflection_m` is the signed, unwrapped floor arc. Negative means lagging a positive spin. The older small-height approximation is a magnitude and is inaccurate for the default large drop. Use `coriolis_drop` directly to vary height independently. A release on the axis would never reach the floor.

## License

MIT © 2026 proofgauge

### Checking the Studio preview

Run `dysonring studio` and open the local URL printed by the command.
The preview, readings and downloads update together. During an update the
links are unavailable, so a slow response for an earlier slider position
cannot export the wrong result. Reset the preset to retry after an error.
On narrow screens, the preview follows the controls.

Run `python -m pytest -q tests/test_studio_page.py` with Node.js on PATH
to check the JavaScript served by Python as well as input validation.

To check the layout locally, start `dysonring studio` on the loopback address.
With Node.js, Playwright and Chromium installed, run the command below in a
second terminal. Set `STUDIO_URL` to the local URL printed by Studio.
The test checks the actual page at eight widths from 320 to 1280 pixels.
Playwright is only needed for this test.

```sh
node tests/check-studio.cjs "$STUDIO_URL"
```
