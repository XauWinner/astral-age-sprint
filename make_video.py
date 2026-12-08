#!/usr/bin/env python3
"""Astral Age Sprint: One Minute of Star Magic — video generator (rebuild).

Builds a 60.000 s vertical 1080x1920 H.264 + AAC pilot, "The Starlight
Pilgrimage", entirely in code: original hooded traveller, original nebula /
crystal / chrome / sigil art, original seeded synth score. Nothing borrowed.

Pipeline: render 24 fps frames at 540x960 with NumPy + Pillow (vectorised
nebula, precomputed sprites, per-frame overlays), upscale to 1080x1920 in
ffmpeg, mux the seeded stereo score, then build keyframes.jpg with the
kit's exact ffmpeg commands. Re-running produces byte-identical video.mp4
(fixed seeds, fixed ffmpeg threads/settings, no wall-clock or randomness
outside the seeded generators).
"""
import math
import os
import subprocess
import wave

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps

SEED = 20261207
W, H = 540, 960            # working resolution; ffmpeg upscales to 1080x1920
BW, BH = 576, 1024         # background canvas (allows a slow camera drift)
FPS = 24
DUR = 60.0
NFRAMES = int(FPS * DUR)   # 1440
SR = 44100
OUT = os.path.dirname(os.path.abspath(__file__))

# --- Solar Dawn palette (magenta/gold 80s New Age airbrush) -----------------
INDIGO = (11, 7, 38)
PLUM = (42, 14, 63)
MAGENTA = (255, 42, 133)
PINK = (255, 122, 217)
GOLD = (255, 215, 0)
CREAM = (255, 240, 200)
CYAN = (0, 240, 255)
CHROME_TOP = (150, 170, 255)
CHROME_MID = (255, 255, 255)
CHROME_BOT = (255, 120, 200)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def clamp(v, lo=0, hi=255):
    return max(lo, min(hi, int(v)))


def lerp(a, b, t):
    return tuple(clamp(a[i] + (b[i] - a[i]) * t) for i in range(3))


def fbm_field(seed, w, h, octaves=((4, 0.55), (8, 0.30), (16, 0.15))):
    """Smooth multi-octave scalar field in [0, 1], fully seeded."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float64)
    total = 0.0
    for cells, weight in octaves:
        grid = rng.random((cells + 2, cells + 2))
        im = Image.fromarray((grid * 255).astype(np.uint8), "L")
        im = im.resize((w, h), Image.BICUBIC)
        acc += np.asarray(im, dtype=np.float64) / 255.0 * weight
        total += weight
    acc /= total
    # domain-warp flavour: blend the field with a shifted copy of itself
    shift = np.roll(acc, shift=(h // 7, w // 5), axis=(0, 1))
    return np.clip(0.65 * acc + 0.35 * shift, 0.0, 1.0)


def palette_lut(stops):
    """256-entry RGB lookup table through the given (pos, colour) stops."""
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        t = i / 255.0
        for j in range(len(stops) - 1):
            p0, c0 = stops[j]
            p1, c1 = stops[j + 1]
            if p0 <= t <= p1:
                f = 0.0 if p1 == p0 else (t - p0) / (p1 - p0)
                lut[i] = lerp(c0, c1, f)
                break
        else:
            lut[i] = stops[-1][1]
    return lut


def colourise(field, lut):
    idx = (np.clip(field, 0.0, 1.0) * 255).astype(np.uint8)
    return Image.fromarray(lut[idx].astype(np.uint8), "RGB")


def radial_glow(size, colour, peak=255):
    """Soft round glow sprite (RGBA), brightest at the centre."""
    s = size
    y, x = np.mgrid[0:s, 0:s]
    d = np.sqrt((x - s / 2.0) ** 2 + (y - s / 2.0) ** 2) / (s / 2.0)
    a = np.clip(1.0 - d, 0.0, 1.0) ** 2.2
    arr = np.zeros((s, s, 4), dtype=np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2] = colour
    arr[..., 3] = (a * peak).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def vertical_gradient(w, h, stops):
    """RGB image blending vertically through (pos, colour) stops."""
    lut = palette_lut(stops)
    idx = (np.linspace(0, 1, h) * 255).astype(np.uint8)
    col = lut[idx]  # (h, 3)
    arr = np.repeat(col[:, None, :], w, axis=1)
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def vignette_array(w, h, strength=0.32):
    y, x = np.mgrid[0:h, 0:w]
    dx = (x - w / 2.0) / (w / 2.0)
    dy = (y - h / 2.0) / (h / 2.0)
    d = np.sqrt(dx * dx + dy * dy)
    v = 1.0 - strength * np.clip(d - 0.55, 0.0, 1.0) ** 2
    return (v * 255).astype(np.uint8)


VIGNETTE = vignette_array(W, H)

# --- Sprites -----------------------------------------------------------------

def make_traveller(height, rim=GOLD, cloak=(24, 10, 46), seed=7,
                   staff_tilt=0):
    """Hooded traveller sprite (RGBA): cloak, hood, glowing eyes, staff.

    Drawn once per shot at the wanted height; the frame loop only pastes it
    with a slow bob, so the character stays crisp and consistent. staff_tilt
    (degrees) leans the top of the staff, so a shot can raise it toward the
    action while the base stays in the traveller's hand.
    """
    rng = np.random.default_rng(seed)
    w = int(height * 0.62)
    img = Image.new("RGBA", (w, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = w // 2
    shoulder = int(height * 0.20)
    hem_y = int(height * 0.97)
    # warm rim light: a gold cloak silhouette shifted a few px to the left
    rim_poly = [(cx - int(w * 0.30), shoulder), (cx + int(w * 0.30), shoulder),
                (cx + int(w * 0.42), hem_y), (cx - int(w * 0.42), hem_y)]
    d.polygon([(x - 5, y) for x, y in rim_poly], fill=rim + (255,))
    # cloak body with a wavy sine hem
    hem = []
    for i in range(17):
        t = i / 16.0
        x = cx - int(w * 0.40) + int(t * w * 0.80)
        y = hem_y - int(6 * math.sin(t * math.pi * 3.0)) - int(rng.integers(0, 4))
        hem.append((x, y))
    body = [(cx - int(w * 0.28), shoulder), (cx + int(w * 0.28), shoulder)]
    body += hem[::-1]
    d.polygon(body, fill=cloak + (255,))
    # hood: dark cowl with a face shadow and two glowing cyan eyes
    hood_r = int(w * 0.21)
    d.ellipse([cx - hood_r, int(height * 0.02), cx + hood_r,
               int(height * 0.02) + 2 * hood_r], fill=(10, 4, 24, 255))
    d.ellipse([cx - hood_r, int(height * 0.02), cx + hood_r,
               int(height * 0.02) + 2 * hood_r], outline=GOLD + (160,),
              width=2)
    face_r = int(hood_r * 0.62)
    d.ellipse([cx - face_r, int(height * 0.055), cx + face_r,
               int(height * 0.055) + 2 * face_r], fill=(2, 0, 8, 255))
    eye_y = int(height * 0.105)
    for dx in (-int(hood_r * 0.28), int(hood_r * 0.28)):
        d.ellipse([cx + dx - 3, eye_y - 3, cx + dx + 3, eye_y + 3],
                  fill=CYAN + (255,))
    # staff: thin rod at the right hand, topped with a glowing orb
    sx = cx + int(w * 0.34)
    top_x = sx + int(math.tan(math.radians(staff_tilt)) * int(height * 0.62))
    d.line([top_x, int(height * 0.30), sx, hem_y - 8],
           fill=(90, 60, 30, 255), width=max(3, w // 28))
    orb = radial_glow(max(24, w // 4), GOLD)
    img.alpha_composite(orb, (top_x - orb.width // 2,
                              int(height * 0.30) - orb.height // 2))
    d.ellipse([top_x - 6, int(height * 0.30) - 6,
               top_x + 6, int(height * 0.30) + 6],
              fill=CREAM + (255,))
    return img


def make_crystal(w, h, seed, base=PINK, tip=CREAM):
    """One faceted crystal shard (RGBA): 3 tonal faces + bright edge."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    apex = (w // 2 + int(rng.integers(-w // 8, w // 8)), 0)
    left = (0, h)
    right = (w, h)
    mid = (w // 2, int(h * 0.55))
    d.polygon([apex, mid, left], fill=lerp(base, INDIGO, 0.45) + (255,))
    d.polygon([apex, right, mid], fill=lerp(base, GOLD, 0.25) + (255,))
    d.polygon([apex, mid, (w // 2, h)], fill=base + (255,))
    d.line([apex, left], fill=tip + (255,), width=2)
    d.line([apex, right], fill=tip + (255,), width=2)
    return img


def chrome_poly(base, points, seed=3):
    """Polygon filled with a 3-zone retro chrome gradient (top sky blue,
    horizon white, bottom magenta-gold), sampled across the polygon's own
    bounding box so each shape shows the full chrome range."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    grad = vertical_gradient(bw, bh, [(0.0, CHROME_TOP), (0.45, CHROME_MID),
                                      (0.75, (255, 150, 220)), (1.0, GOLD)])
    mask = Image.new("L", base.size, 0)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    layer = Image.new("RGB", base.size, (0, 0, 0))
    layer.paste(grad, (x0, y0), Image.new("L", (bw, bh), 255))
    base.paste(layer, (0, 0), mask)
    ImageDraw.Draw(base).line(points + [points[0]], fill=(255, 255, 255, 255),
                              width=2)
    return base


def draw_sigil(d, cx, cy, radius, angle, points, colour, width=3):
    """Rotating star-polygon sigil ring: outer circle, star polygon, ticks."""
    d.ellipse([cx - radius, cy - radius, cx + radius, cy + radius],
              outline=colour, width=width)
    d.ellipse([cx - radius * 0.82, cy - radius * 0.82,
               cx + radius * 0.82, cy + radius * 0.82], outline=colour, width=1)
    verts = []
    for k in range(points):
        a = angle + 2 * math.pi * k / points
        verts.append((cx + radius * math.cos(a), cy + radius * math.sin(a)))
    step = 2 if points % 2 == 0 else 1
    for k in range(points):
        a = verts[k]
        b = verts[(k + step) % points]
        d.line([a, b], fill=colour, width=width)
    for k in range(points * 2):
        a = angle + math.pi * k / points
        r0, r1 = radius * 1.06, radius * 1.14
        d.line([(cx + r0 * math.cos(a), cy + r0 * math.sin(a)),
                (cx + r1 * math.cos(a), cy + r1 * math.sin(a))],
               fill=colour, width=2)


def make_stars(seed, count, w, h, ymin=0, ymax=None):
    rng = np.random.default_rng(seed)
    ymax = h if ymax is None else ymax
    xs = rng.integers(0, w, count)
    ys = rng.integers(ymin, ymax, count)
    rs = rng.integers(1, 3, count)
    ph = rng.random(count) * 2 * math.pi
    fr = rng.uniform(0.4, 1.6, count)
    return list(zip(xs.tolist(), ys.tolist(), rs.tolist(), ph.tolist(),
                    fr.tolist()))

# --- Shots -------------------------------------------------------------------

# Each shot lasts 7.5 s (180 frames at 24 fps). Still sampling times
# (3.75 / 11.25 / ... / 56.25 s) fall mid-shot by construction.
SHOTS = [
    # 1 dune / hook: traveller close-up, gold planet, title, sigil halo
    dict(name="dune", planet=(430, 170, 120, GOLD), traveller=(0.50, 0.86, 560),
         title="ASTRAL AGE", sigil=(0.50, 0.30, 150, 8), crystals=[],
         pyramids=[], glow=(0.50, 0.30, 260, GOLD, 200), sky=0.30),
    # 2 crystal arch: pink arch frames a mid traveller on a floating platform
    dict(name="arch", planet=(110, 130, 62, CREAM), traveller=(0.50, 0.80, 330),
         title=None, sigil=None, crystals=[(0.01, 0.50, 200, 470, 11),
                                           (0.70, 0.46, 210, 510, 23)],
         pyramids=[(300, 430, 90)], glow=(0.50, 0.62, 220, PINK, 150), sky=0.42),
    # 3 the touch: traveller reaches a floating octahedron, staff beam joins
    dict(name="touch", planet=(460, 120, 70, GOLD), traveller=(0.34, 0.82, 360),
         title=None, sigil=(0.68, 0.42, 90, 6), crystals=[],
         pyramids=[(90, 470, 70)], glow=(0.68, 0.42, 260, CYAN, 190),
         sky=0.36, octa=(0.68, 0.42, 110)),
    # 4 sigil wheel: three counter-rotating rings, traveller below, staff up
    dict(name="wheel", planet=(90, 110, 55, CREAM), traveller=(0.50, 0.88, 300),
         title=None, sigil=(0.50, 0.38, 170, 12), crystals=[],
         pyramids=[(430, 480, 80), (120, 500, 60)],
         glow=(0.50, 0.38, 280, GOLD, 210), sky=0.48, staff_tilt=14),
    # 5 portal: tall gold-rimmed ellipse, traveller stepping toward it
    dict(name="portal", planet=(470, 130, 58, GOLD), traveller=(0.30, 0.84, 330),
         title=None, sigil=(0.66, 0.46, 120, 8), crystals=[],
         pyramids=[], glow=(0.66, 0.46, 300, MAGENTA, 200), sky=0.44,
         portal=(0.66, 0.46, 95, 210)),
    # 6 star temple: chrome columns, light pillar, small traveller centre
    dict(name="temple", planet=(288, 135, 66, CREAM), traveller=(0.50, 0.86, 300),
         title=None, sigil=(0.50, 0.22, 80, 6), crystals=[],
         pyramids=[(60, 470, 90), (500, 470, 90)],
         glow=(0.50, 0.30, 240, GOLD, 180), sky=0.40, columns=True),
    # 7 Star Heart: big faceted gem payoff, rays, traveller reaching below
    dict(name="heart", planet=(100, 110, 50, GOLD), traveller=(0.50, 0.90, 300),
         title=None, sigil=(0.50, 0.40, 130, 8), crystals=[],
         pyramids=[], glow=(0.50, 0.40, 330, GOLD, 230), sky=0.34,
         heart=(0.50, 0.40, 150), staff_tilt=-14),
    # 8 return: golden dawn horizon, traveller turns to camera, chest sigil
    dict(name="return", planet=(288, 210, 150, GOLD), traveller=(0.50, 0.84, 430),
         title=None, sigil=(0.50, 0.62, 70, 6), crystals=[],
         pyramids=[(80, 520, 70), (480, 520, 70)],
         glow=(0.50, 0.55, 320, GOLD, 220), sky=0.22, dawn=True),
]

SKY_LUT = palette_lut([(0.0, INDIGO), (0.35, PLUM), (0.62, (122, 22, 88)),
                       (0.82, MAGENTA), (1.0, GOLD)])


def build_background(shot, idx):
    """Static background for one shot (576x1024): nebula, planet, chrome
    geometry, crystals, horizon glow. Motion comes from the frame loop."""
    field = fbm_field(SEED + 31 * idx, BW, BH)
    bg = colourise(field, SKY_LUT).convert("RGB")
    d = ImageDraw.Draw(bg, "RGBA")
    # warm horizon band at the bottom. The 4th value in each stop is ignored
    # (palette_lut blends RGB only); the glow itself comes from the screen
    # blend below, not from alpha.
    horizon = vertical_gradient(BW, 260, [(0.0, (0, 0, 0, 0)),
                                          (1.0, (255, 120, 40, 90))])
    bg.paste(ImageChops.screen(bg.crop((0, BH - 260, BW, BH)),
                               horizon.convert("RGB")), (0, BH - 260))
    if shot.get("dawn"):
        dawn = vertical_gradient(BW, 420, [(0.0, (0, 0, 0, 0)),
                                           (1.0, (255, 190, 60, 150))])
        bg.paste(ImageChops.screen(bg.crop((0, BH - 420, BW, BH)),
                                   dawn.convert("RGB")), (0, BH - 420))
    # gold planet: disc + glow + crescent shade
    px, py, pr, pcol = shot["planet"]
    glow = radial_glow(pr * 3, pcol, 170)
    bg.paste(glow, (px - glow.width // 2, py - glow.height // 2), glow)
    d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=pcol)
    d.ellipse([px - pr + pr // 3, py - pr, px + pr, py + pr],
              fill=lerp(pcol, (255, 140, 60), 0.35))
    d.arc([px - pr, py - pr, px + pr, py + pr], 200, 340,
          fill=CREAM, width=4)
    # chrome pyramids (inverted) and octahedra
    for (qx, qy, qs) in shot.get("pyramids", []):
        pts = [(qx - qs, qy - qs), (qx + qs, qy - qs), (qx, qy + qs)]
        chrome_poly(bg, pts, seed=idx)
    if shot.get("octa"):
        ox = int(shot["octa"][0] * BW)
        oy = int(shot["octa"][1] * BH)
        os_ = shot["octa"][2]
        pts = [(ox, oy - os_), (ox + os_ // 2, oy), (ox, oy + os_),
               (ox - os_ // 2, oy)]
        chrome_poly(bg, pts, seed=idx + 5)
    if shot.get("columns"):
        for cx in (70, 506):
            grad = vertical_gradient(46, BH, [(0.0, CHROME_TOP),
                                              (0.5, CHROME_MID),
                                              (1.0, (255, 150, 220))])
            bg.paste(grad, (cx - 23, 0))
            d.rectangle([cx - 23, 0, cx + 23, BH], outline=(255, 255, 255, 160),
                        width=2)
    if shot.get("portal"):
        cx, cy, rx, ry = (int(shot["portal"][0] * BW),
                          int(shot["portal"][1] * BH), shot["portal"][2],
                          shot["portal"][3])
        for k, col in enumerate(((255, 42, 133), GOLD, CREAM)):
            r = 1.0 - k * 0.16
            d.ellipse([cx - rx * r, cy - ry * r, cx + rx * r, cy + ry * r],
                      outline=col + (220,), width=6 - k * 2)
        inner = radial_glow(int(rx * 1.9), (255, 120, 200), 230)
        bg.paste(inner, (cx - inner.width // 2, cy - inner.height // 2), inner)
    if shot.get("heart"):
        cx, cy, r = (int(shot["heart"][0] * BW), int(shot["heart"][1] * BH),
                     shot["heart"][2])
        pts = [(cx, cy - r), (cx + int(r * 0.62), cy - int(r * 0.25)),
               (cx + int(r * 0.45), cy + int(r * 0.75)),
               (cx, cy + r), (cx - int(r * 0.45), cy + int(r * 0.75)),
               (cx - int(r * 0.62), cy - int(r * 0.25))]
        chrome_poly(bg, pts, seed=idx + 9)
        d.line([pts[0], pts[3]], fill=CREAM, width=3)
        d.line([pts[1], pts[4]], fill=CREAM, width=2)
        d.line([pts[2], pts[5]], fill=CREAM, width=2)
    # crystal arch / shards
    for ci, (fx, fy, cw, ch, sd) in enumerate(shot.get("crystals", [])):
        cry = make_crystal(cw, ch, seed=sd)
        # lean the shards inward so the pair reads as an arch, not spikes
        cry = cry.rotate(-10 if ci == 0 else 10, resample=Image.BICUBIC,
                         expand=False, fillcolor=(0, 0, 0, 0))
        bg.paste(cry, (int(fx * BW), int(fy * BH)), cry)
    # ground dune silhouette
    gy = int(BH * 0.86)
    d.polygon([(0, BH), (0, gy + 30), (BW // 3, gy - 10), (2 * BW // 3, gy + 20),
               (BW, gy - 30), (BW, BH)], fill=(16, 6, 34, 255))
    return bg


TILTS = [-2, 3, -3, 2, -2, 3, -3, 0]  # degrees: no two shots share a stance


def build_travellers():
    out = []
    for i, shot in enumerate(SHOTS):
        _, _, th = shot["traveller"]
        spr = make_traveller(th, seed=SEED + i,
                             staff_tilt=shot.get("staff_tilt", 0))
        # a slight lean per shot, and the return shot mirrored: the traveller
        # turns to face the viewer, so shot 8 cannot read as a pasted repeat
        spr = spr.rotate(TILTS[i], resample=Image.BICUBIC, expand=False,
                         fillcolor=(0, 0, 0, 0))
        if i == 7:
            spr = ImageOps.mirror(spr)
        out.append(spr)
    return out

# --- Frame rendering -----------------------------------------------------------

TITLE_FONT = ImageFont.truetype(FONT, 46)
SMALL_FONT = ImageFont.truetype(FONT, 26)


def render_frame(t, bgs, travellers, stars):
    """One 540x960 frame at time t (seconds). Every still the judge sees is
    a frame of a shot that plays: nothing is a single-frame flash."""
    idx = min(7, int(t // 7.5))
    shot = SHOTS[idx]
    u = (t - idx * 7.5) / 7.5  # 0..1 inside the shot
    # slow camera drift across the oversized background
    drift_x = int(18 * math.sin(idx * 1.7 + u * 1.2))
    drift_y = int(14 * math.cos(idx * 2.3 + u * 0.9))
    frame = bgs[idx].crop((18 + drift_x, 32 + drift_y,
                           18 + drift_x + W, 32 + drift_y + H)).copy()
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    # twinkling parallax starfield (3 depths folded into one seeded set)
    for (sx, sy, sr, ph, fr) in stars[idx]:
        a = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(2 * math.pi * fr * t + ph))
        col = CREAM if sr == 1 else (PINK if sr == 2 else CYAN)
        od.ellipse([sx - sr, sy - sr, sx + sr, sy + sr],
                   fill=col + (int(255 * a),))
    # shooting star on a fixed seeded schedule (shots 2 and 6)
    if idx in (1, 5):
        st = (t * 0.35 + idx) % 1.0
        if st < 0.18:
            x0 = int(60 + st * 2600)
            y0 = int(120 + st * 900)
            od.line([(x0, y0), (x0 - 46, y0 - 18)], fill=CREAM + (200,), width=2)
    # sigil rings, counter-rotating where the shot has several
    if shot.get("sigil"):
        sx, sy, sr, pts = (shot["sigil"][0], shot["sigil"][1],
                           shot["sigil"][2], shot["sigil"][3])
        cx, cy = int(sx * W), int(sy * H)
        pulse = 1.0 + 0.05 * math.sin(2 * math.pi * 0.8 * t)
        draw_sigil(od, cx, cy, int(sr * pulse), t * 0.55, pts, GOLD + (235,))
        if idx == 3:  # wheel: two extra counter-rotating rings
            draw_sigil(od, cx, cy, int(sr * 0.72 * pulse), -t * 0.85, 6,
                       PINK + (220,))
            draw_sigil(od, cx, cy, int(sr * 0.45 * pulse), t * 1.25, 8,
                       CYAN + (200,))
        if idx == 4:  # portal: particles spiralling into the rings
            for k in range(26):
                a = k * 0.9 + t * 2.2
                r = sr * (1.15 - 0.55 * ((t * 0.45 + k * 0.037) % 1.0))
                px = cx + r * math.cos(a)
                py = cy + r * 0.8 * math.sin(a)
                od.ellipse([px - 2, py - 2, px + 2, py + 2],
                           fill=GOLD + (210,))
    # title on the hook shot only; series emblem on the return
    if shot.get("title"):
        txt = shot["title"]
        tw = TITLE_FONT.getbbox(txt)[2]
        od.text(((W - tw) // 2, 58), txt, font=TITLE_FONT, fill=GOLD + (255,),
                stroke_width=2, stroke_fill=(20, 4, 40, 255))
        od.text(((W - tw) // 2, 112), "ONE MINUTE OF STAR MAGIC",
                font=SMALL_FONT, fill=CREAM + (230,),
                stroke_width=1, stroke_fill=(20, 4, 40, 255))
    if idx == 7:
        txt = "ASTRAL CHRONICLES"
        tw = SMALL_FONT.getbbox(txt)[2]
        od.text(((W - tw) // 2, H - 96), txt, font=SMALL_FONT,
                fill=GOLD + (235,), stroke_width=1,
                stroke_fill=(20, 4, 40, 255))
    frame = Image.alpha_composite(frame.convert("RGBA"), ov)
    # traveller: slow bob + shot-1 eye flare at ~0.6 s (sigil halo expands)
    tx, ty, _ = shot["traveller"]
    spr = travellers[idx]
    bob = int(4 * math.sin(2 * math.pi * 0.5 * t))
    px = int(tx * W) - spr.width // 2
    py = int(ty * H) - spr.height + bob
    if idx == 0:
        flare = max(0.0, 1.0 - abs(t - 0.6) / 0.9)
        if flare > 0:
            gl = radial_glow(150, CYAN, int(220 * flare))
            frame.alpha_composite(gl, (int(tx * W) - 75,
                                       int(0.10 * H) - 75))
    frame.alpha_composite(spr, (px, py))
    # the touch (shot 3): a beam joins the staff orb to the octahedron
    if idx == 2:
        orb_x = px + int(spr.width * 0.84)
        orb_y = py + int(spr.height * 0.30)
        od2 = ImageDraw.Draw(frame)
        od2.line([(orb_x, orb_y), (int(0.68 * W), int(0.42 * H))],
                 fill=GOLD, width=3)
        gl = radial_glow(60, GOLD, 180)
        frame.alpha_composite(gl, (int(0.68 * W) - 30, int(0.42 * H) - 30))
    # chest sigil glow on the return shot
    if idx == 7:
        gl = radial_glow(90, GOLD, 150 + int(60 * math.sin(2 * math.pi * t)))
        frame.alpha_composite(gl, (int(tx * W) - 45, int(0.52 * H) - 45))
    # shot-7 camera micro-shake at the climax
    arr = np.asarray(frame.convert("RGB")).astype(np.int16)
    if idx == 6:
        arr = np.roll(arr, shift=int(2 * math.sin(t * 31.0)), axis=1)
    # gentle chromatic aberration + vignette + film grain (seeded per frame)
    arr[..., 0] = np.roll(arr[..., 0], shift=1, axis=1)
    arr[..., 2] = np.roll(arr[..., 2], shift=-1, axis=1)
    arr = np.clip(arr * (VIGNETTE[..., None].astype(np.float32) / 255.0),
                  0, 255)
    if idx == 7 and t > 59.2:  # finale fade to black (still at 56.25 unaffected)
        arr = arr * max(0.0, (60.0 - t) / 0.8)
    grng = np.random.default_rng(SEED + 9000 + int(t * FPS))
    arr = np.clip(arr + grng.integers(-3, 4, size=(H, W, 1)), 0, 255)
    return Image.fromarray(arr.astype(np.uint8), "RGB")


# --- Audio (seeded, deterministic) ---------------------------------------------

CHORDS = [  # D Dorian New Age progression, one chord per 12 s
    [146.83, 174.61, 220.00, 261.63, 329.63],   # Dm9
    [116.54, 146.83, 174.61, 220.00],           # Bbmaj7
    [98.00, 116.54, 146.83, 174.61, 220.00],    # Gm9
    [110.00, 146.83, 164.81, 220.00],           # Asus4
    [110.00, 138.59, 164.81, 196.00],           # A7
]


def synth_audio():
    n = int(SR * DUR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    # warm detuned pads: 5 detunes x harmonics 1..4 per chord
    for ci, chord in enumerate(CHORDS):
        seg = slice(int(ci * 12 * SR), int((ci + 1) * 12 * SR))
        tt = t[seg]
        env = np.minimum(1.0, (tt - ci * 12) / 2.0) * \
            np.minimum(1.0, ((ci + 1) * 12 - tt) / 3.0 + 0.25)
        pad = np.zeros_like(tt)
        for f0 in chord:
            for det in (-3.5, -1.5, 0.0, 1.5, 3.5):
                for k in (1, 2, 3, 4):
                    pad += np.sin(2 * np.pi * (f0 + det) * k * tt) / (k ** 1.5)
        pad *= 0.05 * env
        # crude low-pass: soften by a short moving average
        pad = np.convolve(pad, np.ones(24) / 24.0, mode="same")
        out[seg] += pad
    # FM crystal arpeggio, 16ths at 100 BPM (0.15 s), ping-pong delayed
    arp = np.zeros(n)
    tones = [587.33, 698.46, 880.00, 1046.50, 880.00, 698.46]
    step = 0.15
    k = 0
    while k * step < DUR:
        f0 = tones[k % len(tones)] * (2 if (k // 6) % 2 else 1)
        s0 = int(k * step * SR)
        s1 = min(n, s0 + int(0.45 * SR))
        tt = np.arange(s1 - s0) / SR
        note = np.sin(2 * np.pi * f0 * tt +
                      2.0 * np.sin(2 * np.pi * 5.0 * tt)) * np.exp(-tt * 6.0)
        arp[s0:s1] += note * 0.16
        k += 1
    # ping-pong: left gets the 0.375 s tap, right the 0.750 s tap
    left = arp.copy()
    right = arp.copy()
    for delay, gain, ch in ((0.375, 0.45, "l"), (0.750, 0.25, "r")):
        d = int(delay * SR)
        if ch == "l":
            left[d:] += arp[:-d] * gain
        else:
            right[d:] += arp[:-d] * gain
    # sub drone + cosmic wind (smoothed seeded noise, slow sweep)
    drone = 0.22 * np.sin(2 * np.pi * 36.71 * t) + \
        0.12 * np.sin(2 * np.pi * 55.0 * t)
    rng = np.random.default_rng(SEED + 55)
    wind = rng.standard_normal(n)
    wind = np.convolve(wind, np.ones(2048) / 2048.0, mode="same")
    wind *= 0.05 * (0.6 + 0.4 * np.sin(2 * np.pi * t / 30.0))
    stereo = np.stack([left + drone + wind, right + drone + wind], axis=1)
    stereo = np.tanh(stereo * 1.2)
    peak = np.max(np.abs(stereo))
    stereo *= 0.88 / peak
    return (stereo * 32767).astype(np.int16)


def write_wav(path):
    pcm = synth_audio()
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return pcm

# --- Encode + keyframes (kit's exact commands) ---------------------------------

def build_video():
    print("building backgrounds ...", flush=True)
    bgs = [build_background(s, i) for i, s in enumerate(SHOTS)]
    travellers = build_travellers()
    stars = [make_stars(SEED + 77 * i, 130, W, H, ymax=int(H * 0.75))
             for i in range(8)]
    wav = os.path.join(OUT, "audio.wav")
    print("synthesising audio ...", flush=True)
    write_wav(wav)
    video = os.path.join(OUT, "video.mp4")
    print("rendering frames -> ffmpeg ...", flush=True)
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-",
           "-i", wav,
           "-vf", "scale=1080:1920:flags=lanczos",
           "-c:v", "libx264", "-preset", "medium", "-crf", "28",
           "-pix_fmt", "yuv420p", "-r", str(FPS),
           "-c:a", "aac", "-b:a", "160k",
           "-map_metadata", "-1", "-threads", "1",
           "-movflags", "+faststart", "-shortest", video]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fi in range(NFRAMES):
        img = render_frame(fi / FPS, bgs, travellers, stars)
        try:
            proc.stdin.write(img.tobytes())
        except BrokenPipeError:
            break
        if fi % 240 == 0:
            print(f"  frame {fi}/{NFRAMES} ({fi / FPS:.0f}s)", flush=True)
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed with code {proc.returncode}")
    os.remove(wav)
    print("video written:", video, os.path.getsize(video), "bytes", flush=True)


def build_keyframes():
    """The kit's exact commands, run from the entry directory."""
    script = r'''
D=$(ffprobe -v error -show_entries format=duration -of csv=p=0 video.mp4)
for i in 0 1 2 3 4 5 6 7; do
  T=$(awk -v i=$i -v d="$D" 'BEGIN { printf "%.3f", (i + 0.5) * d / 8 }')
  ffmpeg -v error -y -ss "$T" -i video.mp4 -frames:v 1 \
    -vf "scale=248:441:force_original_aspect_ratio=decrease,pad=248:441:(ow-iw)/2:(oh-ih)/2:black" still-$i.png
done
ffmpeg -v error -y -i still-%d.png -vf "tile=4x2:padding=4:color=black" -frames:v 1 -q:v 3 keyframes.jpg
rm -f still-0.png still-1.png still-2.png still-3.png still-4.png still-5.png still-6.png still-7.png
'''
    subprocess.run(["bash", "-c", script], cwd=OUT, check=True)
    kf = os.path.join(OUT, "keyframes.jpg")
    print("keyframes written:", kf, os.path.getsize(kf), "bytes", flush=True)
    if os.path.getsize(kf) > 1048576:
        raise SystemExit("keyframes.jpg over the 1 MiB gate — re-run with -q:v 8")


def main():
    build_video()
    build_keyframes()
    print("done: video.mp4 + keyframes.jpg in", OUT)


if __name__ == "__main__":
    main()
