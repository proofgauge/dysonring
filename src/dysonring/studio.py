"""Dark-mode local megastructure web studio for dysonring (stdlib HTTP server)."""

from __future__ import annotations

import io
import json
import math
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .presets import PRESET_LIST, analysis_json, analyze, get_preset, telemetry
from .renderer import render_frame

_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>dysonring Studio — Megastructure Engineering Lab</title>
<style>
:root { color-scheme: dark; }
:root{--bg:#04050a;--panel:#0b0d15;--border:#232a3a;--text:#e8ecf4;--muted:#8a94a8;--accent:#ffc85a;--cyan:#50e1f5}
*{box-sizing:border-box}
body{margin:0;font-family:ui-sans-serif,system-ui,sans-serif;background:var(--bg);color:var(--text);display:flex;min-height:100vh}
aside{width:320px;background:var(--panel);border-right:1px solid var(--border);padding:20px;display:flex;flex-direction:column;gap:12px}
h1{margin:0;font-size:20px;letter-spacing:.08em;color:var(--accent)}.sub{color:var(--muted);font-size:12px;margin-top:2px}
label{display:flex;flex-direction:column;gap:5px;font-size:12px;color:var(--muted)}
.row{display:flex;justify-content:space-between;color:var(--text);font-weight:600}
select,input[type=range]{width:100%;background:#080a11;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:7px}
input[type=range]{padding:0;accent-color:var(--accent)}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:8px}
button,a.dl{background:#141a28;color:var(--text);border:1px solid #34405a;border-radius:6px;padding:9px;font-size:12px;font-weight:600;text-align:center;text-decoration:none;cursor:pointer}
a.dl.primary{background:#b8862a;border-color:var(--accent);color:#120c02}
.stats{font-family:ui-monospace,monospace;font-size:11px;color:var(--muted);background:#080a11;border:1px solid var(--border);border-radius:6px;padding:10px;line-height:1.6;white-space:pre-line}
main{flex:1;display:flex;align-items:center;justify-content:center;padding:24px}
#preview{max-width:100%;max-height:86vh;border:1px solid var(--border);border-radius:8px;box-shadow:0 16px 48px rgba(0,0,0,.6)}
aside, main, select { min-width: 0; }
.stats { white-space: pre-wrap; overflow-wrap: anywhere; }
a[aria-disabled="true"] { opacity: .5; cursor: wait; }
#preview[hidden] { display: none; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
@media (max-width: 760px) {
  body { flex-direction: column; }
  aside { width: 100%; border-right: 0; padding: 14px; }
  main { padding: 14px; }
  #preview { width: 100%; height: auto; object-fit: contain; }
  select, button, .btns a { font-size: 16px; min-height: 44px; }
  input[type=range] { min-height: 32px; }
  .row { gap: 6px; flex-wrap: wrap; }
  .btns { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .btns button { grid-column: 1 / -1; }
  .btns > span:empty { display: none; }
}
</style></head><body>
<aside>
<div><h1>DYSONRING STUDIO</h1><div class="sub">Dyson Swarm · O'Neill Cylinder · Orbital Ring · Space Elevator · Statites · Matrioshka Brain · MIT</div></div>
<label>Megastructure Preset<select id="preset">__OPTIONS__</select></label>
<label><span class="row"><span>Swarm Coverage / Shading</span><span id="v_cov">preset</span></span><input id="cov" type="range" min="0.1" max="100" step="0.1" value="5"/></label>
<label><span class="row"><span>Radius (km)</span><span id="v_radius">preset</span></span><input id="radius" type="range" min="0.5" max="200000000" step="0.5" value="4"/></label>
<label><span class="row"><span>Rotation RPM</span><span id="v_rpm">preset</span></span><input id="rpm" type="range" min="0.05" max="3" step="0.01" value="0.47"/></label>
<label><span class="row"><span>Material Strength</span><span id="v_strength">preset</span></span><input id="strength" type="range" min="0.5" max="130" step="0.1" value="7"/></label>
<div class="btns">
<button id="resetBtn" type="button">Reset to Preset</button><span></span>
<a id="dlPng" class="dl primary" href="#">Export PNG</a><a id="dlJson" class="dl" href="#">Export JSON</a>
</div>
<div class="stats" id="stats" role="status" aria-live="polite">Loading telemetry...</div>
</aside>
<main><img id="preview" alt="Megastructure engineering simulation"/></main>
<script>
const ids=["preset","cov","radius","rpm","strength"];
const el=Object.fromEntries(ids.map(k=>[k,document.getElementById(k)]));
let touched={cov:false,radius:false,rpm:false,strength:false};
const units={cov:[" %",1],radius:[" km",1],rpm:[" RPM",2],strength:[" GPa",1]};
function q(){const p=new URLSearchParams({preset:el.preset.value});
 for(const k of ["cov","radius","rpm","strength"]) if(touched[k]) p.set(k,el[k].value);
 return p.toString();}
function fmt(x,n){return (x===null||x===undefined)?"—":Number(x).toLocaleString(undefined,{maximumFractionDigits:n});}
const stats = document.getElementById("stats");
const preview = document.getElementById("preview");
const png = document.getElementById("dlPng");
const jsonLink = document.getElementById("dlJson");
let revision = 0;
let timer;
let pending;

function showResults(d) {
  let t="PRESET: "+d.preset+"\nKIND: "+d.kind+"\nKARDASHEV K: "+fmt(d.kardashev_index,3)+"\nPOWER: "+d.power+
     "\nPEAK STRESS: "+fmt(d.peak_stress_gpa,3)+" GPa\nTEMPERATURE: "+fmt(d.shell_temp_k,0)+" K\nMASS: "+fmt(d.mass_kg,3)+" kg\nSTATUS: "+d.status;
    if(d.kind==="cylinder") t+="\nSPIN: "+fmt(d.rpm,3)+" RPM · "+fmt(d.artificial_gravity_g,3)+" g\nCORIOLIS DEFLECTION: "+fmt(Math.abs(d.coriolis_deflection_m),1)+" m";
    if(d.kind==="elevator") t+="\nTAPER RATIO: "+fmt(d.taper_ratio,2)+"\nΔv SAVED: "+fmt(d.launch_delta_v_saved_km_s,2)+" km/s";
    if(d.kind==="ring") t+="\nROTOR: "+fmt(d.rotor_speed_km_s,2)+" km/s vs orbit "+fmt(d.orbital_speed_km_s,2)+" km/s";
    if(d.kind==="matrioshka") t+="\nLANDAUER: "+Number(d.landauer_ops_s).toExponential(2)+" ops/s";
    stats.textContent=t;
}

// One generation owns the numbers, the preview and both download URLs.
async function loadResult(query, version) {
  pending = new AbortController();
  try {
    const response = await fetch("/api/analyze?" + query, {signal: pending.signal});
    const data = await response.json();
    if (version !== revision) return;
    if (!response.ok || data.error) throw new Error(data.error || "Analysis failed.");
    const image = new Image();
    image.src = "/api/render.png?" + query;
    await image.decode();
    if (version !== revision) return;
    showResults(data);
    preview.src = image.src;
    preview.hidden = false;
    png.href = image.src + "&download=1";
    jsonLink.href = "/api/analysis.json?" + query;
    for (const link of [png, jsonLink]) link.removeAttribute("aria-disabled");
  } catch (error) {
    if (version === revision) {
      stats.textContent = "Preview unavailable. " + error.message;
    }
  } finally {
    if (version === revision) {
      pending = null;
      stats.removeAttribute("aria-busy");
    }
  }
}

function refresh(){
 for(const k of ["cov","radius","rpm","strength"]) document.getElementById("v_"+k).textContent=touched[k]?Number(el[k].value).toFixed(units[k][1])+units[k][0]:"preset";
  const version = ++revision;
  clearTimeout(timer);
  if (pending) pending.abort();
  for (const link of [png, jsonLink]) {
    link.removeAttribute("href");
    link.setAttribute("aria-disabled", "true");
  }
  preview.hidden = true;
  stats.setAttribute("aria-busy", "true");
  stats.textContent = "Updating preview…";
  timer = setTimeout(() => loadResult(q(), version), 120);
}

function resetControls() {
  for (const key in touched) {
    touched[key] = false;
    el[key].value = el[key].defaultValue;
  }
  refresh();
}
for (const key of ids) {
  el[key].addEventListener("input", () => {
    if (key === "preset") {
      resetControls();
    } else {
      touched[key] = true;
      refresh();
    }
  });
}
document.getElementById("resetBtn").onclick = resetControls;
refresh();
</script></body></html>"""


def studio_html() -> str:
    opts = "".join(f'<option value="{p.key}">{p.title}</option>' for p in PRESET_LIST)
    return _HTML.replace("__OPTIONS__", opts)


def parse_params(query: dict[str, list[str]]) -> dict:
    preset = query.get("preset", ["mercury-dyson-swarm"])[0]
    get_preset(preset)

    def f(name: str) -> float | None:
        if name not in query or query[name][0] == "":
            return None
        value = float(query[name][0])
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return value

    def clamp(v: float | None, lo: float, hi: float) -> float | None:
        return None if v is None else min(max(v, lo), hi)

    return {
        "preset": preset,
        "coverage_pct": clamp(f("cov"), 0.01, 100.0),
        "radius_km": clamp(f("radius"), 0.1, 1.0e9),
        "rpm": clamp(f("rpm"), 0.0, 10.0),
        "strength_gpa": clamp(f("strength"), 0.1, 200.0),
    }


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send(self, status: int, ctype: str, body: bytes, filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", studio_html().encode("utf-8"))
            return
        if parsed.path not in ("/api/render.png", "/api/analysis.json", "/api/analyze"):
            self._send(HTTPStatus.NOT_FOUND, "application/json", b'{"error":"not found"}')
            return
        try:
            prm = parse_params(query)
            a = analyze(prm["preset"], coverage_pct=prm["coverage_pct"], radius_km=prm["radius_km"],
                        rpm=prm["rpm"], strength_gpa=prm["strength_gpa"])
        except (ValueError, KeyError) as exc:
            self._send(HTTPStatus.BAD_REQUEST, "application/json", json.dumps({"error": str(exc)}).encode())
            return
        name = prm["preset"]
        if parsed.path == "/api/render.png":
            buf = io.BytesIO()
            render_frame(a, 960, 600).save(buf, format="PNG")
            dl = f"{name}.png" if "download" in query else None
            self._send(HTTPStatus.OK, "image/png", buf.getvalue(), filename=dl)
        elif parsed.path == "/api/analysis.json":
            body = json.dumps(analysis_json(a), indent=1).encode("utf-8")
            self._send(HTTPStatus.OK, "application/json", body, filename=f"{name}-analysis.json")
        else:
            self._send(HTTPStatus.OK, "application/json", json.dumps(telemetry(a)).encode("utf-8"))


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioHandler)


def run_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = create_server(host, port)
    print(f"dysonring studio running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = ["StudioHandler", "create_server", "parse_params", "run_studio", "studio_html"]
