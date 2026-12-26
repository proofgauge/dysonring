"""Command-line interface for dysonring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .presets import PRESET_KEYS, analysis_json, analyze, list_presets, telemetry
from .renderer import render_demo_gif, render_frame, render_proof_sheet
from .studio import run_studio


def _sim_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", default="mercury-dyson-swarm", choices=PRESET_KEYS, help="Megastructure preset")
    p.add_argument("--coverage", type=float, default=None, help="Swarm coverage / insolation shading override (%%)")
    p.add_argument("--radius", type=float, default=None, help="Radius override (km)")
    p.add_argument("--rpm", type=float, default=None, help="Cylinder rotation override (RPM)")
    p.add_argument("--strength", type=float, default=None, help="Material strength override (GPa)")


def _kw(args: argparse.Namespace) -> dict:
    return {"coverage_pct": args.coverage, "radius_km": args.radius, "rpm": args.rpm, "strength_gpa": args.strength}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dysonring",
        description="Kardashev-scale megastructure physics & engineering simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List the six megastructure presets")

    p_ren = sub.add_parser("render", help="Render a preset to PNG")
    _sim_args(p_ren)
    p_ren.add_argument("--width", type=int, default=960)
    p_ren.add_argument("--height", type=int, default=600)
    p_ren.add_argument("-o", "--output", required=True, help="Output PNG path")

    p_an = sub.add_parser("analyze", help="Print or export megastructure engineering telemetry as JSON")
    _sim_args(p_an)
    p_an.add_argument("--curves", action="store_true", help="Include telemetry-strip curves")
    p_an.add_argument("-o", "--output", default=None, help="Output JSON path (default: stdout)")

    p_sheet = sub.add_parser("sheet", help="Render the 3x2 proof sheet of all megastructures")
    p_sheet.add_argument("-o", "--output", default="docs/proof-sheet.png")

    p_demo = sub.add_parser("demo", help="Render the Dyson swarm assembly / O'Neill rotation demo GIF (480x270, 10 fps)")
    p_demo.add_argument("-o", "--output", default="docs/demo.gif")

    p_studio = sub.add_parser("studio", help="Launch the dark-mode local web studio")
    p_studio.add_argument("--host", default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ("analyze", "render"):
        try:
            a = analyze(args.preset, **_kw(args))
        except ValueError as exc:
            parser.error(str(exc))
    if args.command == "list":
        for p in list_presets():
            print(f"{p.key:24s} | {p.kind:10s} | {p.material:12s} | {p.title}")
        return 0
    if args.command == "render":
        img = render_frame(a, args.width, args.height)
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out, format="PNG")
        print(f"Rendered PNG: {out} ({args.width}x{args.height}) {json.dumps(telemetry(a))}")
        return 0
    if args.command == "analyze":
        data = analysis_json(a) if args.curves else telemetry(a)
        text = json.dumps(data, indent=1)
        if args.output:
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
            print(f"Exported analysis JSON: {out}")
        else:
            print(text)
        return 0
    if args.command == "sheet":
        print(f"Rendered proof sheet: {render_proof_sheet(args.output)}")
        return 0
    if args.command == "demo":
        out = render_demo_gif(args.output)
        print(f"Rendered demo GIF: {out} ({out.stat().st_size:,} bytes)")
        return 0
    if args.command == "studio":
        run_studio(host=args.host, port=args.port)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
