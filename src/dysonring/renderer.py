"""Dark sci-fi engineering renderer, 3x2 proof sheet and demo GIF for dysonring."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import megastructure as mg
from .presets import PRESET_LIST, Analysis, analyze

BG = (4, 5, 10)
TEXT = (232, 236, 244)
MUTED = (138, 148, 168)
GOLD = (255, 200, 90)
CYAN = (80, 225, 245)
VIOLET = (180, 130, 255)
AMBER = (255, 160, 70)
GREEN = (110, 235, 160)
RED = (255, 100, 110)


def _font(size: float, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for root in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu/"):
        p = Path(root + name)
        if p.exists():
            return ImageFont.truetype(str(p), max(6, int(round(size))))
    return ImageFont.load_default()


def _mono(size: float):
    for root in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu/"):
        p = Path(root + "DejaVuSansMono.ttf")
        if p.exists():
            return ImageFont.truetype(str(p), max(6, int(round(size))))
    return ImageFont.load_default()


def _starfield(w: int, h: int, seed: int = 11) -> Image.Image:
    img = Image.new("RGB", (w, h), BG)
    rng = np.random.default_rng(seed)
    d = ImageDraw.Draw(img)
    n = int(w * h / 1300)
    xs, ys, br, tint = rng.uniform(0, w, n), rng.uniform(0, h, n), rng.uniform(0.2, 1, n), rng.uniform(0, 1, n)
    for x, y, b, t in zip(xs, ys, br, tint, strict=True):
        v = int(60 + 180 * b * b)
        col = (v, v, min(255, v + 20)) if t < 0.75 else (v, int(v * 0.9), int(v * 0.75))
        r = 1 if b > 0.93 else 0
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
    # faint nebula
    neb = Image.new("RGB", (w, h), (0, 0, 0))
    nd = ImageDraw.Draw(neb)
    nd.ellipse([w * 0.05, h * 0.2, w * 0.55, h * 0.9], fill=(14, 8, 30))
    nd.ellipse([w * 0.5, h * 0.05, w * 0.95, h * 0.7], fill=(6, 14, 26))
    neb = neb.filter(ImageFilter.GaussianBlur(w / 12))
    arr = np.asarray(img).astype(np.int16) + np.asarray(neb).astype(np.int16)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _add_layer(img: Image.Image, layer: Image.Image) -> None:
    arr = np.asarray(img).astype(np.int16) + np.asarray(layer).astype(np.int16)
    img.paste(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)))


def _glow(img: Image.Image, draw_fn, blur: float, gain: float = 1.0) -> None:
    layer = Image.new("RGB", img.size, (0, 0, 0))
    draw_fn(ImageDraw.Draw(layer))
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    if gain != 1.0:
        layer = Image.fromarray(np.clip(np.asarray(layer).astype(np.float32) * gain, 0, 255).astype(np.uint8))
    _add_layer(img, layer)


def _lerp(c0, c1, t):
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c0, c1, strict=True))


def _dim(c, f):
    return tuple(int(v * f) for v in c)


THERMAL = [(255, 250, 230), (255, 210, 90), (255, 130, 60), (200, 70, 120), (120, 90, 220), (70, 160, 255)]


def _thermal(t_k: float):
    x = min(max((math.log10(max(t_k, 3.0)) - math.log10(15)) / (math.log10(1300) - math.log10(15)), 0.0), 1.0)
    x = (1 - x) * (len(THERMAL) - 1)
    i = min(int(x), len(THERMAL) - 2)
    return _lerp(THERMAL[i], THERMAL[i + 1], x - i)


def _rot(pts: np.ndarray, rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    y, z = y * cx - z * sx, y * sx + z * cy
    x, z = x * cy + z * sy, -x * sy + z * cy
    x, y = x * cz - y * sz, x * sz + y * cz
    return np.stack([x, y, z], axis=1)


def _circle3d(radius: float, n: int = 240, tilt: float = 0.0, node: float = 0.0, phase: float = 0.0) -> np.ndarray:
    th = np.linspace(0, 2 * math.pi, n) + phase
    pts = np.stack([radius * np.cos(th), radius * np.sin(th), np.zeros(n)], axis=1)
    return _rot(pts, tilt, 0.0, node)


def _sun(img: Image.Image, cx: float, cy: float, r: float, s: float, color=(255, 190, 70)) -> None:
    _glow(img, lambda d: d.ellipse([cx - r * 2.2, cy - r * 2.2, cx + r * 2.2, cy + r * 2.2], fill=_dim(color, 0.55)),
          22 * s)
    _glow(img, lambda d: d.ellipse([cx - r * 1.2, cy - r * 1.2, cx + r * 1.2, cy + r * 1.2], fill=color), 6 * s)
    d = ImageDraw.Draw(img)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=_lerp(color, (255, 255, 240), 0.45))
    d.ellipse([cx - r * 0.55, cy - r * 0.55, cx + r * 0.55, cy + r * 0.55], fill=(255, 250, 225))


def _planet(img: Image.Image, cx: float, cy: float, r: float, base, light, bands: bool = False,
            light_dir=(-0.6, -0.4)) -> None:
    """Shaded sphere lit from light_dir."""
    size = int(2 * r) + 2
    yy, xx = np.mgrid[0:size, 0:size]
    nx = (xx - size / 2) / r
    ny = (yy - size / 2) / r
    rr = nx * nx + ny * ny
    mask = rr <= 1.0
    nz = np.sqrt(np.clip(1 - rr, 0, 1))
    lx, ly = light_dir
    lz = 0.7
    norm = math.sqrt(lx * lx + ly * ly + lz * lz)
    lam = np.clip((nx * lx + ny * ly + nz * lz) / norm, 0, 1)
    shade = 0.08 + 0.92 * lam
    col = np.zeros((size, size, 3))
    for k in range(3):
        col[..., k] = base[k] * (1 - lam[..., None][..., 0] * 0) * shade + (light[k] - base[k]) * lam * 0.5
    if bands:
        band = 0.85 + 0.15 * np.sin(ny * 14)
        col *= band[..., None]
    # atmosphere rim
    rim = np.clip((rr - 0.75) / 0.25, 0, 1) * mask * lam
    for k in range(3):
        col[..., k] += rim * (light[k] * 0.35)
    rgba = np.dstack([np.clip(col, 0, 255), mask * 255]).astype(np.uint8)
    sph = Image.fromarray(rgba, "RGBA")
    img.paste(sph, (int(cx - size / 2), int(cy - size / 2)), sph)


# ------------------------------------------------------------------------------------------
def _scene_swarm(img, a: Analysis, box, s, progress, spin):
    x0, y0, x1, y1 = box
    cx, cy = x0 + (x1 - x0) * 0.40, (y0 + y1) / 2
    R = min((x1 - x0) * 0.34, (y1 - y0) * 0.46)
    n_rings = int(a.preset.params["rings"])
    built = progress * n_rings
    cov = a.metrics["coverage_fraction"]
    rings = []
    for i in range(n_rings):
        frac = min(max(built - i, 0.0), 1.0)
        if frac <= 0:
            continue
        rad = R * (0.62 + 0.38 * (i % 3) / 2.0) * (1.0 + 0.0 * i)
        tilt = 1.05 + 0.35 * math.sin(i * 1.7)
        node = i * math.pi / n_rings * 2 + spin
        pts = _circle3d(rad, 360, tilt=tilt, node=node, phase=spin * 2 + i)
        rings.append((i, frac, pts))
    dens = 0.35 + 0.65 * min(cov / 0.1, 1.0)

    def glow(d):
        for _, frac, pts in rings:
            m = int(len(pts) * frac)
            if m > 1:
                d.line([(cx + p[0], cy + p[1] * 0.98) for p in pts[:m]], fill=_dim(GOLD, 0.8 * dens), width=int(3 * s) + 1)

    _glow(img, glow, 5 * s)
    # back halves first, sun, then front halves
    def draw_halves(front: bool):
        d = ImageDraw.Draw(img)
        for _i, frac, pts in rings:
            m = int(len(pts) * frac)
            for k in range(m):
                p = pts[k]
                if (p[2] > 0) != front:
                    continue
                if k % 3:
                    continue
                depth = 0.55 + 0.45 * (p[2] / R + 1) / 2
                sz = (1.3 + 1.2 * depth) * s
                col = _lerp((200, 140, 40), (255, 236, 170), depth)
                col = _dim(col, 0.55 + 0.45 * dens)
                d.rectangle([cx + p[0] - sz, cy + p[1] - sz * 0.7, cx + p[0] + sz, cy + p[1] + sz * 0.7], fill=col)

    draw_halves(False)
    _sun(img, cx, cy, R * 0.27, s)
    draw_halves(True)
    d = ImageDraw.Draw(img)
    lab = f"{a.metrics['orbit_radius_au']:.3f} AU · {cov * 100:.1f}% coverage · {built:.1f}/{n_rings} rings"
    d.text((cx, y1 - 8 * s), lab, fill=MUTED, font=_mono(10 * s), anchor="ms")
    # mercury feedstock inset
    mx, my = x0 + 34 * s, y1 - 40 * s
    _planet(img, mx, my, 13 * s, (90, 80, 75), (200, 185, 170))
    d = ImageDraw.Draw(img)
    d.text((mx + 20 * s, my), f"Mercury feedstock\n{a.metrics['mercury_mass_fraction'] * 100:.4f}% of mass",
           fill=MUTED, font=_font(9.5 * s))


def _scene_cylinder(img, a: Analysis, box, s, progress, spin):
    x0, y0, x1, y1 = box
    cx, cy = x0 + (x1 - x0) * 0.37, (y0 + y1) / 2 + 4 * s
    R = min((y1 - y0) * 0.36, (x1 - x0) * 0.22)
    L = R * 2.4
    ang = math.radians(-18)
    ax = np.array([math.cos(ang), math.sin(ang)])
    up = np.array([-math.sin(ang), math.cos(ang)])
    squash = 0.36
    rot = spin * 2 * math.pi * 0.5 + progress * 0.0

    def P(t, phi):
        # t along axis [-1,1], phi around
        c = math.cos(phi + rot)
        sn = math.sin(phi + rot)
        p = np.array([cx, cy]) + ax * (t * L / 2) + up * (R * c) + ax * (R * squash * sn * 0.0)
        p = p + ax * (R * squash * sn)
        return p, sn

    def strip_poly(phi0, phi1, t0=-1, t1=1, n=24):
        pts = []
        for k in range(n + 1):
            pts.append(P(t0, phi0 + (phi1 - phi0) * k / n)[0])
        for k in range(n, -1, -1):
            pts.append(P(t1, phi0 + (phi1 - phi0) * k / n)[0])
        return [tuple(p) for p in pts]

    # outline body
    body = strip_poly(0, 2 * math.pi, n=90)
    d = ImageDraw.Draw(img)
    d.polygon(body, fill=(14, 18, 30))
    # 3 land strips (green) and 3 windows separated by 60 degrees; only draw those facing viewer (sn>?)
    for j in range(6):
        phi0 = j * math.pi / 3
        phi1 = phi0 + math.pi / 3
        mid = (phi0 + phi1) / 2 + rot
        facing = math.sin(mid)
        if facing <= -0.05:
            continue
        shade = 0.45 + 0.55 * max(facing, 0)
        if j % 2 == 0:
            col = _dim((70, 170, 100), shade)
            d.polygon(strip_poly(phi0, phi1, n=12), fill=col)
            # terrain speckles
            rng = np.random.default_rng(j + 3)
            for _ in range(26):
                t = rng.uniform(-0.9, 0.9)
                ph = rng.uniform(phi0 + 0.08, phi1 - 0.08)
                p, sn = P(t, ph)
                if sn > 0:
                    rr = rng.uniform(1.0, 2.4) * s
                    d.ellipse([p[0] - rr, p[1] - rr * 0.6, p[0] + rr, p[1] + rr * 0.6],
                              fill=_dim((120, 210, 130) if rng.random() > 0.4 else (50, 120, 190), shade))
        else:
            col = _dim((60, 120, 190), shade)
            d.polygon(strip_poly(phi0, phi1, n=12), fill=col)
            # window glow with sunlight
            for q in range(1, 6):
                t = -1 + 2 * q / 6
                p_a, _ = P(t, phi0 + 0.06)
                p_b, _ = P(t, phi1 - 0.06)
                d.line([tuple(p_a), tuple(p_b)], fill=_dim((170, 220, 255), shade), width=max(1, int(s)))
    # end caps
    cap = [tuple(P(1, ph)[0]) for ph in np.linspace(0, 2 * math.pi, 80)]
    d.polygon(cap, fill=(22, 26, 42), outline=(120, 200, 230))
    cap0 = [tuple(P(-1, ph)[0]) for ph in np.linspace(0, 2 * math.pi, 80)]
    d.line(cap0 + [cap0[0]], fill=(90, 150, 190), width=max(1, int(1.2 * s)))
    # rim glow
    _glow(img, lambda dd: dd.line([tuple(P(-1, ph)[0]) for ph in np.linspace(0, 2 * math.pi, 80)] + [tuple(P(-1, 0)[0])],
                                  fill=_dim(CYAN, 0.6), width=int(2 * s) + 1), 4 * s)
    d = ImageDraw.Draw(img)
    d.line([tuple(P(-1, ph)[0]) for ph in np.linspace(0, 2 * math.pi, 80)], fill=CYAN, width=max(1, int(1.4 * s)))
    d.line([tuple(P(1, ph)[0]) for ph in np.linspace(0, 2 * math.pi, 80)], fill=_dim(CYAN, 0.8), width=max(1, int(1.2 * s)))
    # longitudinal seams
    for j in range(6):
        ph = j * math.pi / 3
        if math.sin(ph + rot) > 0:
            d.line([tuple(P(-1, ph)[0]), tuple(P(1, ph)[0])], fill=(150, 170, 200), width=max(1, int(s)))
    # axis + spin arrow
    c_ax, _ = P(0, 0)
    p_l = np.array([cx, cy]) - ax * (L / 2 + R * squash + 26 * s)
    p_r = np.array([cx, cy]) + ax * (L / 2 + R * squash + 30 * s)
    for k in range(0, 40, 2):
        q0 = p_l + (p_r - p_l) * k / 40
        q1 = p_l + (p_r - p_l) * (k + 1) / 40
        d.line([tuple(q0), tuple(q1)], fill=(110, 120, 150), width=1)
    d.text(tuple(p_l - ax * 4 * s), "spin axis", fill=MUTED, font=_font(9 * s), anchor="rm")
    # rotation arrow near left cap
    hub = np.array([cx, cy]) - ax * (L / 2 + R * squash)
    arc_r = R * 0.55
    bb = [hub[0] - arc_r, hub[1] - arc_r * 0.8, hub[0] + arc_r, hub[1] + arc_r * 0.8]
    d.arc(bb, 200, 330, fill=AMBER, width=max(1, int(2 * s)))
    tipx = hub[0] + arc_r * math.cos(math.radians(330))
    tipy = hub[1] + arc_r * 0.8 * math.sin(math.radians(330))
    d.polygon([(tipx + 5 * s, tipy + 2 * s), (tipx - 4 * s, tipy - 3 * s), (tipx - 1 * s, tipy + 6 * s)], fill=AMBER)
    d.text((hub[0], hub[1] + arc_r * 0.8 + 12 * s), f"ω = {a.metrics['rpm']:.2f} RPM", fill=AMBER,
           font=_mono(10 * s), anchor="mm")

    # Coriolis drop inset (cross-section) on the left
    ix, iy = x0 + (x1 - x0) * 0.845, y0 + (y1 - y0) * 0.64
    ir = min((x1 - x0) * 0.105, (y1 - y0) * 0.25)
    d.ellipse([ix - ir, iy - ir, ix + ir, iy + ir], outline=CYAN, width=max(1, int(1.5 * s)), fill=(8, 12, 22))
    d.ellipse([ix - ir * 0.93, iy - ir * 0.93, ix + ir * 0.93, iy + ir * 0.93], outline=(30, 50, 70))
    drop = mg.coriolis_drop(a.metrics["omega_rad_s"], a.preset.radius_km * 1e3, a.preset.params["drop_m"], n=60)
    pts = drop["path"]
    R_m = a.preset.radius_km * 1e3
    scale = ir / R_m
    # rotate so release point is at top
    rel = pts[0]
    a0 = math.atan2(rel[0], -rel[1])
    ca, sa = math.cos(-a0), math.sin(-a0)
    scr = []
    for p in pts:
        xr = p[0] * ca - p[1] * sa
        yr = p[0] * sa + p[1] * ca
        scr.append((ix + xr * scale, iy + yr * scale))
    m = max(2, int(len(scr) * min(1.0, progress * 1.2)))
    d.line([(ix, iy - (R_m - a.preset.params["drop_m"]) * scale), (ix, iy + ir)], fill=(60, 70, 95), width=1)
    _glow(img, lambda dd: dd.line(scr[:m], fill=AMBER, width=int(2 * s) + 1), 3 * s)
    d = ImageDraw.Draw(img)
    d.line(scr[:m], fill=(255, 210, 120), width=max(1, int(1.8 * s)))
    d.ellipse([ix - 3 * s, iy - (R_m - a.preset.params["drop_m"]) * scale - 3 * s, ix + 3 * s,
               iy - (R_m - a.preset.params["drop_m"]) * scale + 3 * s], fill=TEXT)
    ex, ey = scr[m - 1]
    d.ellipse([ex - 3.5 * s, ey - 3.5 * s, ex + 3.5 * s, ey + 3.5 * s], fill=AMBER)
    d.text((ix, iy - ir - 6 * s), "CORIOLIS DROP ARC", fill=MUTED, font=_font(9 * s, bold=True), anchor="ms")
    d.text((ix, iy + ir + 8 * s),
           f"{a.preset.params['drop_m']:.0f} m drop → {abs(drop['deflection_m']):.0f} m deflection",
           fill=AMBER, font=_mono(9.5 * s), anchor="mt")
    d.text((ix, iy + ir + 22 * s), f"rim speed {a.metrics['rim_speed_m_s']:.0f} m/s", fill=MUTED,
           font=_mono(9.5 * s), anchor="mt")


def _scene_ring(img, a: Analysis, box, s, progress, spin):
    x0, y0, x1, y1 = box
    cx, cy = x0 + (x1 - x0) * 0.40, (y0 + y1) / 2 + 6 * s
    Rp = min((y1 - y0) * 0.33, (x1 - x0) * 0.20)
    alt = a.metrics["altitude_km"]
    Rr = Rp * (1.62 + alt / 1600.0)
    sq = 0.70
    tilt = math.radians(-12)
    ct, st = math.cos(tilt), math.sin(tilt)

    def ell(r, th):
        ex, ey = r * math.cos(th), r * sq * math.sin(th)
        return cx + ex * ct - ey * st, cy + ex * st + ey * ct

    ths = np.linspace(0, 2 * math.pi, 240)
    n_p = 48

    def dots_back(im):
        dd = ImageDraw.Draw(im)
        for k in range(n_p):
            t = 2 * math.pi * k / n_p + progress * 1.5
            if math.sin(t) <= 0:
                x, y = ell(Rr, t)
                dd.ellipse([x - 2.2 * s, y - 2.2 * s, x + 2.2 * s, y + 2.2 * s], fill=(150, 200, 220))

    def dots_front(im):
        def g(dd):
            for k in range(n_p):
                t = 2 * math.pi * k / n_p + progress * 1.5
                if math.sin(t) > 0:
                    x, y = ell(Rr, t)
                    dd.ellipse([x - 2.6 * s, y - 2.6 * s, x + 2.6 * s, y + 2.6 * s], fill=(210, 250, 255))
        _glow(im, g, 3 * s)
        g(ImageDraw.Draw(im))

    back = [ell(Rr, t) for t in ths if math.sin(t) <= 0]
    front = [ell(Rr, t) for t in ths if math.sin(t) >= 0]
    _glow(img, lambda d: d.line([ell(Rr, t) for t in ths], fill=_dim(CYAN, 0.9), width=int(3 * s) + 1), 6 * s)
    d = ImageDraw.Draw(img)
    d.line(back, fill=_dim(CYAN, 0.45), width=max(1, int(1.4 * s)))
    # towers: 6 equally spaced; draw behind ones first
    towers = int(a.preset.params["towers"])
    tpos = []
    for j in range(towers):
        th = 2 * math.pi * j / towers + math.pi / towers + spin * 0.0
        tpos.append(th)
    def draw_towers(front_side):
        dd = ImageDraw.Draw(img)
        for th in tpos:
            if (math.sin(th) >= 0) != front_side:
                continue
            top = ell(Rr, th)
            # ground point on planet surface slightly toward centre
            gx = cx + (top[0] - cx) * (Rp / Rr) * 0.985
            gy = cy + (top[1] - cy) * (Rp / Rr) * 0.985
            col = GOLD if front_side else _dim(GOLD, 0.5)
            dd.line([top, (gx, gy)], fill=col, width=max(1, int(2.0 * s)))
            # skyhook station where the tether meets the ring
            q = 4.5 * s
            dd.rectangle([top[0] - q, top[1] - q * 0.7, top[0] + q, top[1] + q * 0.7], fill=(255, 240, 200), outline=col)
            # atmospheric terminus platform
            dd.ellipse([gx - 2.5 * s, gy - 2.5 * s, gx + 2.5 * s, gy + 2.5 * s], fill=col)

    draw_towers(False)
    dots_back(img)
    _glow(img, lambda dd: dd.ellipse([cx - Rp * 1.07, cy - Rp * 1.07, cx + Rp * 1.07, cy + Rp * 1.07],
                                     outline=(60, 140, 255), width=int(5 * s)), 6 * s)
    _planet(img, cx, cy, Rp, (20, 50, 110), (70, 140, 230), bands=False)
    # continent hints on the lit side
    cl = Image.new("RGBA", img.size, (0, 0, 0, 0))
    cd = ImageDraw.Draw(cl)
    for (fx, fy, fw, fh) in ((-0.55, -0.35, 0.30, 0.22), (-0.35, 0.05, 0.22, 0.40), (0.05, -0.45, 0.34, 0.20),
                            (-0.05, 0.25, 0.26, 0.18)):
        cd.ellipse([cx + fx * Rp, cy + fy * Rp, cx + (fx + fw) * Rp, cy + (fy + fh) * Rp], fill=(60, 140, 90, 150))
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).ellipse([cx - Rp, cy - Rp, cx + Rp, cy + Rp], fill=255)
    cl.putalpha(Image.fromarray(np.minimum(np.asarray(cl.getchannel("A")), np.asarray(mask))))
    img.paste(cl, (0, 0), cl)
    # continents hint
    d = ImageDraw.Draw(img)
    d.line(front, fill=CYAN, width=max(1, int(2.2 * s)))
    draw_towers(True)
    dots_front(img)
    d = ImageDraw.Draw(img)
    lab_y = y1 - 8 * s
    d.text((cx, lab_y), f"altitude {alt:.0f} km · v_orb {a.metrics['orbital_speed_km_s']:.2f} km/s · "
           f"rotor {a.metrics['rotor_speed_km_s']:.2f} km/s · {towers} skyhook towers",
           fill=MUTED, font=_mono(10 * s), anchor="ms")


def _scene_elevator(img, a: Analysis, box, s, progress, spin):
    x0, y0, x1, y1 = box
    cx = x0 + (x1 - x0) * 0.30
    cy = y1 - (y1 - y0) * 0.30
    Rp = min((y1 - y0) * 0.30, (x1 - x0) * 0.17)
    _planet(img, cx, cy, Rp, (110, 45, 25), (230, 130, 70), bands=True)
    d = ImageDraw.Draw(img)
    # Pavonis Mons anchor on the upper-right limb
    anchor_ang = math.radians(-62)
    axp = cx + Rp * math.cos(anchor_ang)
    ayp = cy + Rp * math.sin(anchor_ang)
    dirv = np.array([math.cos(anchor_ang), math.sin(anchor_ang)])
    reach = min((x1 - cx) * 0.92, (ayp - y0) * 0.92) / max(abs(dirv[0]), abs(dirv[1])) * 0.95
    sync_f = 0.66
    sync = np.array([axp, ayp]) + dirv * reach * sync_f
    cw = np.array([axp, ayp]) + dirv * reach
    _glow(img, lambda dd: dd.line([(axp, ayp), tuple(cw)], fill=_dim(CYAN, 0.7), width=int(2 * s) + 1), 4 * s)
    d = ImageDraw.Draw(img)
    d.line([(axp, ayp), tuple(cw)], fill=CYAN, width=max(1, int(1.6 * s)))
    d.ellipse([axp - 3.5 * s, ayp - 3.5 * s, axp + 3.5 * s, ayp + 3.5 * s], fill=GOLD)
    d.text((axp - 8 * s, ayp + 12 * s), "Pavonis Mons anchor", fill=GOLD, font=_font(9.5 * s), anchor="rm")
    # areostationary marker
    perp = np.array([-dirv[1], dirv[0]])
    d.line([tuple(sync - perp * 14 * s), tuple(sync + perp * 14 * s)], fill=_dim(VIOLET, 0.8), width=1)
    st_r = 9 * s
    d.rounded_rectangle([sync[0] - st_r * 1.4, sync[1] - st_r * 0.8, sync[0] + st_r * 1.4, sync[1] + st_r * 0.8],
                        radius=3 * s, fill=(60, 40, 100), outline=VIOLET, width=max(1, int(1.4 * s)))
    d.text(tuple(sync + perp * 20 * s), f"Areostationary · {a.metrics['areostationary_altitude_km']:,.0f} km",
           fill=VIOLET, font=_font(9.5 * s, bold=True), anchor="lm" if perp[0] > 0 else "rm")
    # counterweight
    cwr = 8 * s
    _glow(img, lambda dd: dd.ellipse([cw[0] - cwr, cw[1] - cwr, cw[0] + cwr, cw[1] + cwr], fill=GOLD), 5 * s)
    d = ImageDraw.Draw(img)
    d.ellipse([cw[0] - cwr, cw[1] - cwr, cw[0] + cwr, cw[1] + cwr], fill=(210, 200, 190), outline=GOLD)
    d.text((cw[0] - 12 * s, cw[1] + 12 * s), "counterweight", fill=MUTED, font=_font(9.5 * s), anchor="rm")
    # climbing capsule
    f = 0.08 + 0.52 * min(progress, 1.0)
    cap = np.array([axp, ayp]) + dirv * reach * f
    d.polygon([tuple(cap + perp * 5 * s - dirv * 6 * s), tuple(cap - perp * 5 * s - dirv * 6 * s),
               tuple(cap - perp * 5 * s + dirv * 6 * s), tuple(cap + perp * 5 * s + dirv * 6 * s)],
              fill=(255, 240, 200), outline=AMBER)
    d.text(tuple(cap - perp * 12 * s), "climber", fill=AMBER, font=_font(9 * s), anchor="rm" if perp[0] > 0 else "lm")
    # moons
    for (mx, my, mr, nm) in ((cx + Rp * 1.9, cy - Rp * 1.5, 4 * s, "Phobos"),):
        d.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=(150, 140, 135))
        d.text((mx + mr + 4 * s, my), nm, fill=MUTED, font=_font(9 * s), anchor="lm")
    d.text((cx, y1 - 8 * s), f"taper ratio {a.metrics['taper_ratio']:.1f} ({a.preset.material}) · "
           f"Kevlar {a.metrics['kevlar_taper_ratio']:.1f} · graphene {a.metrics['graphene_taper_ratio']:.2f}",
           fill=MUTED, font=_mono(10 * s), anchor="ms")


def _scene_statite(img, a: Analysis, box, s, progress, spin):
    x0, y0, x1, y1 = box
    cy = (y0 + y1) / 2
    sx = x0 + (x1 - x0) * 0.10
    ex = x0 + (x1 - x0) * 0.86
    _sun(img, sx, cy, min((y1 - y0) * 0.22, 70 * s), s)
    d = ImageDraw.Draw(img)
    # light rays
    for k in range(-4, 5):
        yy = cy + k * (y1 - y0) * 0.08
        d.line([(sx + 60 * s, cy + k * 12 * s), (ex, yy)], fill=(40, 34, 18), width=1)
    Rp = min((y1 - y0) * 0.17, 52 * s)
    _planet(img, ex, cy, Rp, (20, 50, 110), (80, 150, 235))
    d = ImageDraw.Draw(img)
    # L1 point
    l1x = sx + (ex - sx) * 0.74
    stx = sx + (ex - sx) * 0.64
    d.line([(l1x, cy - (y1 - y0) * 0.36), (l1x, cy + (y1 - y0) * 0.36)], fill=(80, 70, 120), width=1)
    d.text((l1x - 6 * s, y0 + 6 * s), "Sun–Earth L1", fill=VIOLET, font=_font(9.5 * s, bold=True), anchor="rt")
    # statite swarm: cloud of small sails
    spread_y = (y1 - y0) * 0.30
    shade = a.metrics["insolation_reduction_pct"]
    pitch = 11 * s
    lattice = []
    rows = int(2 * spread_y / pitch)
    for j in range(-rows // 2, rows // 2 + 1):
        y = cy + j * pitch
        half = spread_y - abs(j) * pitch * 0.0
        cols = 3 if abs(j) % 2 == 0 else 2
        for i in range(-cols, cols + 1):
            x = stx + i * pitch * 0.95 + (pitch * 0.47 if j % 2 else 0)
            if abs(y - cy) <= half:
                lattice.append((x, y))
    lattice.sort(key=lambda q: abs(q[1] - cy))
    shown = int(len(lattice) * min(1.0, 0.1 + 0.9 * progress))

    def sails(dd, col):
        w = 4.2 * s
        for x, y in lattice[:shown]:
            dd.polygon([(x, y - w), (x + w * 0.85, y - w * 0.5), (x + w * 0.85, y + w * 0.5), (x, y + w),
                        (x - w * 0.85, y + w * 0.5), (x - w * 0.85, y - w * 0.5)], fill=col)

    _glow(img, lambda dd: sails(dd, _dim(CYAN, 0.8)), 3 * s)
    d = ImageDraw.Draw(img)
    sails(d, (190, 240, 255))
    # shadow cone toward earth
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    alpha = int(40 + 60 * min(shade / 2.0, 1.0))
    sd.polygon([(stx, cy - spread_y), (ex, cy - Rp * 1.05), (ex, cy + Rp * 1.05), (stx, cy + spread_y)],
               fill=(20, 30, 60, alpha))
    img.paste(shadow, (0, 0), shadow)
    d = ImageDraw.Draw(img)
    d.text((stx, cy + spread_y + 12 * s), f"statite swarm · −{shade:.1f}% insolation", fill=CYAN,
           font=_font(10 * s, bold=True), anchor="mt")
    d.text((ex, cy + Rp + 12 * s), "Earth", fill=MUTED, font=_font(10 * s), anchor="mt")
    d.text((sx, cy + min((y1 - y0) * 0.22, 70 * s) + 16 * s), "Sun", fill=GOLD, font=_font(10 * s), anchor="mt")
    d.text(((sx + ex) / 2, y1 - 8 * s), f"shade area {a.metrics['shade_area_km2'] / 1e6:.2f} million km² · "
           f"lightness β {a.metrics['lightness_beta']:.2f} · 1.5 million km sunward of L1",
           fill=MUTED, font=_mono(10 * s), anchor="ms")


def _scene_matrioshka(img, a: Analysis, box, s, progress, spin):
    x0, y0, x1, y1 = box
    cx, cy = x0 + (x1 - x0) * 0.40, (y0 + y1) / 2
    Rmax = min((x1 - x0) * 0.34, (y1 - y0) * 0.45)
    shells = a.metrics["shells"]
    radii = [Rmax * f for f in (0.26, 0.48, 0.72, 0.97)]
    sq = 0.92
    n = len(shells)
    for i in reversed(range(n)):
        sh = shells[i]
        frac = min(max(progress * n - i, 0.0), 1.0)
        if frac <= 0:
            continue
        r = radii[i]
        col = _thermal(sh["temperature_k"])
        _glow(img, lambda dd, r=r, col=col: dd.ellipse([cx - r, cy - r * sq, cx + r, cy + r * sq], outline=_dim(col, 0.9),
                                                        width=int(4 * s) + 1), 7 * s)
        d = ImageDraw.Draw(img)
        end = 360 * frac
        d.arc([cx - r, cy - r * sq, cx + r, cy + r * sq], -90, -90 + end, fill=col, width=max(1, int(2.2 * s)))
        # compute nodes
        rng = np.random.default_rng(i)
        for _k in range(int(70 * frac)):
            th = rng.uniform(0, 2 * math.pi * frac) - math.pi / 2 + spin * (0.3 + 0.1 * i)
            x, y = cx + r * math.cos(th), cy + r * sq * math.sin(th)
            q = 1.3 * s
            d.rectangle([x - q, y - q, x + q, y + q], fill=_lerp(col, (255, 255, 255), 0.3))
        if frac >= 1.0:
            ly = cy - r * sq - 1 * s
            lx = cx + r * 0.42
            d.text((lx, ly - 3 * s), f"{sh['temperature_k']:.0f} K · {sh['radius_au']:.2f} AU", fill=col,
                   font=_mono(9.5 * s, ), anchor="ls")
    _sun(img, cx, cy, radii[0] * 0.45, s, color=(255, 200, 90))
    d = ImageDraw.Draw(img)
    d.text((cx, y1 - 8 * s), f"Landauer limit at {shells[-1]['temperature_k']:.0f} K: "
           f"{a.metrics['landauer_ops_s']:.2e} ops/s".replace("e+", "e"), fill=MUTED, font=_mono(10 * s), anchor="ms")


_SCENES = {"swarm": _scene_swarm, "cylinder": _scene_cylinder, "ring": _scene_ring, "elevator": _scene_elevator,
           "statite": _scene_statite, "matrioshka": _scene_matrioshka}


# ------------------------------------------------------------------------------------------
def _sci(x: float) -> str:
    e = int(math.floor(math.log10(x)))
    return f"{x / 10 ** e:.1f}e{e}"


def _mass(kg: float) -> str:
    if kg >= 0.01 * mg.M_MERCURY:
        return f"{kg / mg.M_MERCURY:,.3g} M(Mercury)"
    for sc, u in ((1e12, "Gt"), (1e9, "Mt"), (1e6, "kt")):
        if kg >= sc:
            v = kg / sc
            return f"{v:,.2f} {u}" if v < 1000 else f"{_sci(kg)} kg"
    return f"{kg:,.0f} kg"


def _hud_items(a: Analysis):
    m = a.metrics
    if a.kind == "cylinder":
        power_lbl, power = "HABITAT POWER", mg.format_power(a.power_w)
        temp_lbl, temp = "HABITAT TEMP", f"{a.shell_temp_k:.0f} K"
    elif a.kind == "statite":
        power_lbl, power = "SUNLIGHT BLOCKED", mg.format_power(a.power_w)
        temp_lbl, temp = "SAIL TEMP", f"{a.shell_temp_k:.0f} K"
    elif a.kind == "ring":
        power_lbl, power = "RING POWER", mg.format_power(a.power_w)
        temp_lbl, temp = "AMBIENT TEMP", f"{a.shell_temp_k:.0f} K"
    elif a.kind == "elevator":
        power_lbl, power = "CLIMBER POWER", mg.format_power(a.power_w)
        temp_lbl, temp = "MARS MEAN TEMP", f"{a.shell_temp_k:.0f} K"
    else:
        power_lbl, power = "CAPTURED POWER", mg.format_power(a.power_w)
        temp_lbl = "COLLECTOR TEMP" if a.kind == "swarm" else "INNER SHELL"
        temp = f"{a.shell_temp_k:.0f} K"
    if a.peak_stress_pa > 0:
        stress = f"{a.peak_stress_pa / 1e9:.3f} GPa"
    elif a.kind == "statite":
        stress = f"β {m['lightness_beta']:.2f}"
    else:
        stress = f"{_sci(m['landauer_ops_s'])} ops/s"
    stress_lbl = "PEAK STRESS" if a.peak_stress_pa > 0 else ("LIGHTNESS" if a.kind == "statite" else "LANDAUER COMPUTE")
    return [
        ("KARDASHEV K", f"{a.kardashev:.3f}", GOLD),
        (power_lbl, power, AMBER),
        (stress_lbl, stress, CYAN),
        (temp_lbl, temp, VIOLET),
        ("MASS BUDGET", _mass(a.mass_kg), TEXT),
        ("STATUS", a.status, GREEN if "OVER" not in a.status else RED),
    ]


def _hud(d, items, box, s):
    x0, y0, x1, y1 = box
    d.rounded_rectangle([x0, y0, x1, y1], radius=6 * s, fill=(9, 11, 18), outline=(40, 48, 70), width=1)
    cols, rows = 2, 3
    cw, rh = (x1 - x0) / cols, (y1 - y0) / rows
    for i, (k, v, col) in enumerate(items):
        r, c = divmod(i, cols)
        x = x0 + c * cw + 9 * s
        y = y0 + r * rh
        d.text((x, y + 5 * s), k, fill=MUTED, font=_font(8.5 * s, bold=True))
        size = 13.5 * s
        f = _mono(size)
        while d.textlength(v, font=f) > cw - 16 * s and size > 7 * s:
            size -= 0.5 * s
            f = _mono(size)
        d.text((x, y + 17 * s), v, fill=col, font=f)
    for c in range(1, cols):
        d.line([(x0 + c * cw, y0 + 6 * s), (x0 + c * cw, y1 - 6 * s)], fill=(30, 36, 52))
    for r in range(1, rows):
        d.line([(x0 + 6 * s, y0 + r * rh), (x1 - 6 * s, y0 + r * rh)], fill=(30, 36, 52))


def _strip(img, a: Analysis, box, s):
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    d.rounded_rectangle([x0, y0, x1, y1], radius=6 * s, fill=(9, 11, 18), outline=(40, 48, 70), width=1)
    c = a.curves
    xs = np.asarray(c["x"], dtype=float)
    px0, px1 = x0 + 52 * s, x1 - 56 * s
    py0, py1 = y0 + 22 * s, y1 - 20 * s
    xmin, xmax = float(xs.min()), float(xs.max())

    def X(v):
        return px0 + (v - xmin) / (xmax - xmin) * (px1 - px0)

    for gi in range(6):
        gx = px0 + gi / 5 * (px1 - px0)
        d.line([(gx, py0), (gx, py1)], fill=(22, 26, 38))
        val = xmin + gi / 5 * (xmax - xmin)
        d.text((gx, py1 + 3 * s), f"{val:,.0f}" if abs(val) >= 10 else f"{val:.2f}", fill=MUTED,
               font=_mono(8 * s), anchor="ma")
    d.text((px1, y0 + 5 * s), c["xlabel"], fill=MUTED, font=_font(8.5 * s), anchor="ra")
    title = {"swarm": "KARDASHEV POWER CURVE", "cylinder": "SPIN GRAVITY & RIM SPEED",
             "ring": "ROTOR vs ORBITAL SPEED", "elevator": "TETHER TENSION & TAPER",
             "statite": "SUNSHADE AREA & MASS", "matrioshka": "THERMAL CASCADE"}[a.kind]
    d.text((x0 + 10 * s, y0 + 5 * s), title, fill=TEXT, font=_font(9 * s, bold=True))
    for (label, ys), col, side in ((c["left"], GOLD, "left"), (c["right"], CYAN, "right")):
        ys = np.asarray(ys, dtype=float)
        lo, hi = float(ys.min()), float(ys.max())
        span = max(hi - lo, max(abs(hi), 1e-12) * 0.05)
        lo, hi = lo - 0.08 * span, hi + 0.08 * span

        def Y(v, lo=lo, hi=hi):
            return py1 - (v - lo) / (hi - lo) * (py1 - py0)

        pts = [(X(float(x)), Y(float(y))) for x, y in zip(xs, ys, strict=True)]
        d.line(pts, fill=col, width=max(1, int(1.8 * s)))
        fmt = (lambda v: f"{v:.2f}") if max(abs(lo), abs(hi)) < 100 else (lambda v: f"{v:,.1f}")
        if side == "left":
            d.text((px0 - 5 * s, py0), fmt(hi - 0.08 * span), fill=col, font=_mono(8 * s), anchor="rm")
            d.text((px0 - 5 * s, py1), fmt(lo + 0.08 * span), fill=col, font=_mono(8 * s), anchor="rm")
            d.text((x0 + 10 * s + d.textlength(title, font=_font(9 * s, bold=True)) + 14 * s, y0 + 5 * s),
                   "— " + label, fill=col, font=_font(8.5 * s, bold=True))
        else:
            d.text((px1 + 5 * s, py0), fmt(hi - 0.08 * span), fill=col, font=_mono(8 * s), anchor="lm")
            d.text((px1 + 5 * s, py1), fmt(lo + 0.08 * span), fill=col, font=_mono(8 * s), anchor="lm")
            lw = d.textlength("— " + c["left"][0], font=_font(8.5 * s, bold=True))
            d.text((x0 + 10 * s + d.textlength(title, font=_font(9 * s, bold=True)) + 14 * s + lw + 12 * s, y0 + 5 * s),
                   "— " + label, fill=col, font=_font(8.5 * s, bold=True))
    mk = c.get("marker")
    if mk is not None and xmin <= mk <= xmax:
        mx = X(mk)
        for yy in np.arange(py0, py1, 6 * s):
            d.line([(mx, yy), (mx, min(yy + 3 * s, py1))], fill=(230, 230, 240), width=1)


def render_frame(a: Analysis, width: int = 960, height: int = 600, progress: float = 1.0, spin: float = 0.0,
                 banner: str | None = None) -> Image.Image:
    s = width / 960.0
    img = _starfield(width, height)
    d = ImageDraw.Draw(img)
    p = a.preset
    d.text((18 * s, 9 * s), p.title, fill=TEXT, font=_font(21 * s, bold=True))
    d.text((18 * s, 36 * s), p.tagline, fill=MUTED, font=_font(11.5 * s))
    brand = "proofgauge / dysonring"
    bf = _font(12.5 * s, bold=True)
    d.text((width - 18 * s - d.textlength(brand, font=bf), 12 * s), brand, fill=GOLD, font=bf)
    if banner:
        bff = _font(11 * s, bold=True)
        tw = d.textlength(banner, font=bff)
        d.rounded_rectangle([width - 22 * s - tw, 32 * s, width - 14 * s, 50 * s], radius=4 * s,
                            fill=(40, 28, 8), outline=AMBER)
        d.text((width - 18 * s - tw, 34 * s), banner, fill=AMBER, font=bff)
    top = 58 * s
    strip_h = 118 * s
    strip_top = height - 10 * s - strip_h
    scene = (10 * s, top, width - 10 * s, strip_top - 8 * s)
    _SCENES[a.kind](img, a, scene, s, progress, spin)
    # HUD bottom-left? place top-right of scene
    hw, hh = 300 * s, 104 * s
    hx1 = width - 18 * s
    _hud(ImageDraw.Draw(img), _hud_items(a), (hx1 - hw, top + 6 * s, hx1, top + 6 * s + hh), s)
    _strip(img, a, (10 * s, strip_top, width - 10 * s, height - 10 * s), s)
    return img


def render_preset(key: str, width: int = 960, height: int = 600, **overrides) -> Image.Image:
    return render_frame(analyze(key, **overrides), width, height)


def render_proof_sheet(output: str | Path = "docs/proof-sheet.png") -> Path:
    tw, th, pad, header, cols, rows = 960, 600, 16, 84, 3, 2
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, header + rows * th + (rows + 1) * pad), BG)
    d = ImageDraw.Draw(sheet)
    d.text((pad + 4, 16), "dysonring · Kardashev-scale megastructure physics & engineering simulator",
           fill=TEXT, font=_font(28, bold=True))
    d.text((pad + 4, 54),
           "Dyson swarm · O'Neill cylinder 1 g · Earth orbital ring · Mars space elevator · L1 statite sunshade · "
           "Matrioshka brain thermal cascade · Kardashev index · Stefan–Boltzmann shells · hoop stress · taper ratio · MIT",
           fill=MUTED, font=_font(15))
    for i, p in enumerate(PRESET_LIST):
        tile = render_frame(analyze(p.key), tw, th)
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = header + pad + r * (th + pad)
        sheet.paste(tile, (x, y))
        ImageDraw.Draw(sheet).rectangle([x, y, x + tw - 1, y + th - 1], outline=(44, 52, 72), width=1)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, format="PNG")
    return out


def demo_frames(n: int = 80) -> list[Image.Image]:
    """Dyson swarm assembling ring-by-ring around the Sun, then an O'Neill cylinder rotating."""
    frames = []
    a = analyze("mercury-dyson-swarm")
    n1 = int(n * 0.55)
    for k in range(n1):
        t = k / max(1, n1 - 1)
        prog = min(1.0, t * 1.12)
        rings = prog * a.preset.params["rings"]
        frames.append(render_frame(a, 480, 270, progress=prog, spin=t * 0.6,
                                   banner=f"Dyson swarm assembly · ring {min(9, int(rings) + 1)}/9"))
    frames += [frames[-1]] * 4
    b = analyze("oneill-cylinder-1g")
    n2 = n - n1
    for k in range(n2):
        t = k / max(1, n2 - 1)
        frames.append(render_frame(b, 480, 270, progress=min(1.0, t * 2.5), spin=t * 1.0,
                                   banner="O'Neill cylinder · 0.47 RPM · 1.0 g"))
    frames += [frames[-1]] * 6
    return frames


def render_demo_gif(output: str | Path = "docs/demo.gif") -> Path:
    imgs = demo_frames()
    pal = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in imgs]
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=100, loop=0, optimize=True)
    return out


__all__ = ["demo_frames", "render_demo_gif", "render_frame", "render_preset", "render_proof_sheet"]
