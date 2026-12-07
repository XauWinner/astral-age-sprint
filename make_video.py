"""make_video.py — Astral Age Sprint: One Minute of Star Magic.

Generates the 60-second vertical pilot video (1080x1920, H.264 + AAC) from
original art drawn in code: nebula skies, chrome, crystals, glowing sigils and
one original lead character — a hooded traveller who opens the video and
returns in the final shot. No borrowed footage, art, music or characters.

Run:  python3 make_video.py [--test] [--palette A|B] [--out DIR]
  --test     render one frame per shot (8 PNGs) for visual review
  --palette  A = Nebula Night (violet/cyan), B = Solar Dawn (magenta/gold)
  --out      output dir for video.mp4 (default: current dir)
"""
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 720, 1280
FPS = 24
DUR = 60.0
NSHOTS = 8
SHOT = DUR / NSHOTS

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

PALETTES = {
    "A": dict(  # Nebula Night
        sky_top=(8, 4, 32), sky_bot=(42, 10, 74),
        neb=[(255, 46, 136), (0, 229, 255), (123, 47, 255), (255, 120, 200)],
        chrome_top=(240, 250, 255), chrome_bot=(90, 140, 200),
        rim=(0, 229, 255), orb=(0, 229, 255), sigil=(140, 240, 255),
        cloak=(18, 10, 46), crystal_top=(190, 250, 255), crystal_bot=(0, 180, 220),
        ground=(10, 6, 30), horizon=(255, 110, 170),
    ),
    "B": dict(  # Solar Dawn
        sky_top=(26, 5, 24), sky_bot=(74, 10, 46),
        neb=[(255, 179, 71), (255, 46, 136), (255, 110, 60), (200, 60, 220)],
        chrome_top=(255, 246, 220), chrome_bot=(200, 130, 60),
        rim=(255, 179, 71), orb=(255, 200, 90), sigil=(255, 220, 140),
        cloak=(26, 10, 18), crystal_top=(255, 240, 200), crystal_bot=(220, 90, 160),
        ground=(16, 6, 12), horizon=(255, 179, 71),
    ),
}


# ---------------------------------------------------------------- helpers
def vgrad(top, bot, w=W, h=H):
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    top = np.array(top, dtype=np.float32)[None, None, :]
    bot = np.array(bot, dtype=np.float32)[None, None, :]
    g = top * (1 - t) + bot * t
    return np.repeat(g, w, axis=1).astype(np.uint8)


def screen(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    return (255.0 - (255.0 - a) * (255.0 - b) / 255.0).astype(np.uint8)


def paste(base, layer, xy=(0, 0)):
    """Composite an RGBA layer onto an RGB base, in place."""
    base.paste(layer, xy, layer)
    return base


def add_layer(base, layer, mode="screen"):
    if mode == "screen":
        return Image.fromarray(screen(np.asarray(base), np.asarray(layer)))
    return Image.fromarray(
        np.clip(np.asarray(base).astype(np.int16) + np.asarray(layer).astype(np.int16), 0, 255).astype(np.uint8)
    )


def nebula_layer(rng, blobs, blur=90):
    layer = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(layer)
    for (x, y, rx, ry, c, a) in blobs:
        col = tuple(int(v * a) for v in c)
        d.ellipse([x - rx, y - ry, x + rx, y + ry], fill=col)
    return layer.filter(ImageFilter.GaussianBlur(blur))


def star_list(rng, n, y0=0, y1=H, bright=1.0):
    xs = rng.uniform(0, W, n)
    ys = rng.uniform(y0, y1, n)
    rs = rng.uniform(0.6, 2.4, n)
    bs = rng.uniform(0.35, 1.0, n) * bright
    ph = rng.uniform(0, 2 * math.pi, n)
    return list(zip(xs, ys, rs, bs, ph))


def glow_disc(r, color):
    y, x = np.mgrid[-r:r, -r:r]
    d = np.sqrt(x * x + y * y) / r
    a = np.clip(1 - d, 0, 1) ** 2
    img = np.zeros((2 * r, 2 * r, 4), dtype=np.uint8)
    for i in range(3):
        img[..., i] = color[i]
    img[..., 3] = (a * 255).astype(np.uint8)
    return Image.fromarray(img, "RGBA")


def faceted_orb(cx, cy, r, pal):
    """A real, defined object: a bright faceted orb with a hard glowing edge.

    Radial white-to-gold core, facet spokes and an inner octagon, a bright
    core, and a hard white rim with a thin gold outer ring — a solid
    sun-like heart, not a soft blur and not a lens flare.
    """
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    # tight halo, not a giant soft blur
    halo = glow_disc(int(r * 1.3), pal["orb"])
    layer.alpha_composite(halo, (int(cx - r * 1.3), int(cy - r * 1.3)))
    # radial core: white centre -> gold -> deep warm edge
    s = 2 * r
    yy, xx = np.mgrid[0:s, 0:s]
    dd = np.sqrt((xx - r) ** 2 + (yy - r) ** 2) / r
    core = np.array((255, 255, 240), dtype=np.float32)
    mid = np.array(pal["orb"], dtype=np.float32)
    edge = np.array((255, 90, 80), dtype=np.float32)
    t = np.clip(dd, 0, 1)
    t3 = t[..., None]
    inner = core * (1 - t3 / 0.45) + mid * (t3 / 0.45)
    outer = mid * (1 - (t3 - 0.45) / 0.55) + edge * ((t3 - 0.45) / 0.55)
    col = np.where((t < 0.45)[..., None], inner, outer)
    disc = np.zeros((s, s, 4), dtype=np.uint8)
    disc[..., :3] = np.clip(col, 0, 255).astype(np.uint8)
    disc[..., 3] = np.where(dd <= 1, 255, 0).astype(np.uint8)
    layer.alpha_composite(Image.fromarray(disc, "RGBA"), (int(cx - r), int(cy - r)))
    d = ImageDraw.Draw(layer)
    # facet spokes + inner octagon
    for k in range(8):
        a = math.pi * k / 4 + math.pi / 8
        d.line([(cx, cy), (cx + math.cos(a) * r, cy + math.sin(a) * r)],
               fill=(255, 255, 255, 150), width=3)
    oct_pts = [(cx + math.cos(math.pi * k / 4 + math.pi / 8) * r * 0.55,
                cy + math.sin(math.pi * k / 4 + math.pi / 8) * r * 0.55) for k in range(8)]
    d.polygon(oct_pts, outline=(255, 255, 255, 200))
    # bright core
    d.ellipse([cx - r * 0.30, cy - r * 0.30, cx + r * 0.30, cy + r * 0.30],
              fill=(255, 255, 255, 255))
    # hard glowing edge: white rim + thin gold outer ring
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 255, 255, 255), width=7)
    d.ellipse([cx - r - 7, cy - r - 7, cx + r + 7, cy + r + 7],
              outline=pal["sigil"] + (220,), width=3)
    return layer


def poly_vgrad(layer_draw_target, pts, c_top, c_bot):
    """Fill polygon pts on an RGBA layer with a vertical gradient."""
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    grad = Image.fromarray(vgrad(c_top, c_bot)).convert("RGBA")
    m = np.asarray(mask)
    ga = np.asarray(grad)
    out = np.zeros((H, W, 4), dtype=np.uint8)
    out[..., :3] = ga[..., :3]
    out[..., 3] = m
    return Image.fromarray(out, "RGBA")


def chrome_text(base, text, font, cx, y, grad_top, grad_bot, glow_color, glow_blur=14):
    mask = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(mask)
    tw = d.textlength(text, font=font)
    d.text((cx - tw / 2, y), text, font=font, fill=255)
    # glow underlay
    gm = mask.filter(ImageFilter.GaussianBlur(glow_blur))
    solid = Image.new("RGB", (W, H), glow_color)
    glow = Image.new("RGB", (W, H), (0, 0, 0))
    glow.paste(solid, (0, 0), gm)
    out = add_layer(base, glow)
    # gradient letters
    grad = Image.fromarray(vgrad(grad_top, grad_bot)).convert("RGBA")
    ga = np.asarray(grad)
    m = np.asarray(mask)
    letters = np.zeros((H, W, 4), dtype=np.uint8)
    letters[..., :3] = ga[..., :3]
    letters[..., 3] = m
    out.paste(Image.fromarray(letters, "RGBA"), (0, 0), Image.fromarray(letters, "RGBA"))
    return out


# ---------------------------------------------------------------- character
def traveller_layer(cx, gy, s, cloak, rim, orb_color, staff=True, arm_up=False):
    """Original hooded traveller silhouette, back view, drawn in code."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    # cloak: bell silhouette
    pts = [(cx - 30 * s, gy - 210 * s), (cx + 30 * s, gy - 210 * s),
           (cx + 58 * s, gy - 40 * s), (cx + 72 * s, gy),
           (cx - 72 * s, gy), (cx - 58 * s, gy - 40 * s)]
    d.polygon(pts, fill=cloak + (255,))
    # hood
    d.ellipse([cx - 34 * s, gy - 262 * s, cx + 34 * s, gy - 196 * s], fill=cloak + (255,))
    # face shadow + two glowing eyes
    d.ellipse([cx - 20 * s, gy - 250 * s, cx + 20 * s, gy - 208 * s], fill=(4, 2, 12, 255))
    d.ellipse([cx - 11 * s, gy - 236 * s, cx - 5 * s, gy - 230 * s], fill=(190, 255, 255, 255))
    d.ellipse([cx + 5 * s, gy - 236 * s, cx + 11 * s, gy - 230 * s], fill=(190, 255, 255, 255))
    # rim light on the lit edge
    lw = max(2, int(3 * s))
    d.line([(cx + 30 * s, gy - 210 * s), (cx + 58 * s, gy - 40 * s), (cx + 72 * s, gy)],
           fill=rim + (255,), width=lw)
    d.arc([cx - 34 * s, gy - 262 * s, cx + 34 * s, gy - 196 * s], start=-60, end=60,
          fill=rim + (255,), width=lw)
    if staff:
        if arm_up:
            d.line([(cx + 40 * s, gy - 150 * s), (cx + 86 * s, gy - 230 * s)],
                   fill=(200, 180, 220, 255), width=max(2, int(4 * s)))
            orb = glow_disc(int(30 * s), orb_color)
            layer.alpha_composite(orb, (int(cx + 86 * s - 30 * s), int(gy - 230 * s - 30 * s)))
        else:
            d.line([(cx + 62 * s, gy - 10 * s), (cx + 86 * s, gy - 150 * s)],
                   fill=(200, 180, 220, 255), width=max(2, int(4 * s)))
            orb = glow_disc(int(26 * s), orb_color)
            layer.alpha_composite(orb, (int(cx + 86 * s - 26 * s), int(gy - 150 * s - 26 * s)))
    return layer


def rim_glow(layer, color, blur=9):
    a = layer.split()[3].filter(ImageFilter.GaussianBlur(blur))
    solid = Image.new("RGB", (W, H), color)
    out = Image.new("RGB", (W, H), (0, 0, 0))
    out.paste(solid, (0, 0), a)
    return out


def crystal_layer(cx, base_y, hgt, wid, c_top, c_bot, glow_color):
    pts = [(cx, base_y - hgt), (cx + wid // 2, base_y - hgt * 0.55),
           (cx + wid * 0.28, base_y), (cx - wid * 0.28, base_y),
           (cx - wid // 2, base_y - hgt * 0.55)]
    layer = poly_vgrad(None, pts, c_top, c_bot)
    d = ImageDraw.Draw(layer)
    d.line([pts[0], pts[1]], fill=(255, 255, 255, 220), width=3)
    d.line([pts[0], pts[4]], fill=(255, 255, 255, 160), width=2)
    d.line([pts[0], (cx, base_y)], fill=(255, 255, 255, 90), width=2)
    # glow behind
    glow = glow_disc(int(hgt * 0.55), glow_color)
    back = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    back.alpha_composite(glow, (int(cx - hgt * 0.55), int(base_y - hgt * 0.62)))
    back.alpha_composite(layer)
    return back


def sigil_layer(cx, cy, r, color):
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color + (255,), width=4)
    d.ellipse([cx - r * 0.72, cy - r * 0.72, cx + r * 0.72, cy + r * 0.72],
              outline=color + (200,), width=3)
    for k in range(8):
        a = math.pi * k / 4
        d.line([(cx + math.cos(a) * r * 0.72, cy + math.sin(a) * r * 0.72),
                (cx + math.cos(a) * r, cy + math.sin(a) * r)], fill=color + (255,), width=3)
        d.ellipse([cx + math.cos(a) * r * 0.86 - 6, cy + math.sin(a) * r * 0.86 - 6,
                   cx + math.cos(a) * r * 0.86 + 6, cy + math.sin(a) * r * 0.86 + 6],
                  outline=color + (255,), width=2)
    pts = [(cx, cy - r * 0.45), (cx + r * 0.39, cy + r * 0.22), (cx - r * 0.39, cy + r * 0.22)]
    d.polygon(pts, outline=color + (255,))
    return layer


def planet_layer(cx, cy, r, pal):
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    # ring, back half
    d.ellipse([cx - r * 1.9, cy - r * 0.42, cx + r * 1.9, cy + r * 0.42],
              outline=(220, 230, 255, 200), width=9)
    # disc with horizontal bands
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    yy = np.arange(H)[:, None].astype(np.float32)
    band = 0.5 + 0.5 * np.sin((yy - cy) / r * 5.0)
    top = np.array(pal["chrome_top"], dtype=np.float32)
    bot = np.array(pal["chrome_bot"], dtype=np.float32)
    t = np.clip((yy - (cy - r)) / (2 * r), 0, 1)
    col = top * (1 - t) + bot * t
    col = col * (0.75 + 0.35 * band)
    arr = np.repeat(col[:, None, :], W, axis=1)
    disc = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    dm = np.asarray(mask)
    da = np.asarray(disc)
    out = np.zeros((H, W, 4), dtype=np.uint8)
    out[..., :3] = da[..., :3]
    out[..., 3] = dm
    layer.alpha_composite(Image.fromarray(out, "RGBA"))
    # ring, front half (bottom arc)
    d2 = ImageDraw.Draw(layer)
    d2.arc([cx - r * 1.9, cy - r * 0.42, cx + r * 1.9, cy + r * 0.42],
           start=0, end=180, fill=(235, 242, 255, 255), width=11)
    return layer


def ground_layer(y0, pal, warm=0.0):
    """Dark dune ridge across the lower frame with a lit rim."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    pts = [(0, H), (0, y0 + 60), (180, y0), (420, y0 + 40), (720, y0 - 20), (720, H)]
    d.polygon(pts, fill=pal["ground"] + (255,))
    d.line([(0, y0 + 60), (180, y0), (420, y0 + 40), (720, y0 - 20)],
           fill=pal["horizon"] + (200,), width=3)
    return layer


# ---------------------------------------------------------------- scenes
# Each scene returns (base PIL RGB, glow_map float array HxW 0..1, twinkles, zoom)
# zoom = (start_scale, end_scale, pan_x0, pan_x1) — crop window scale + centre x drift

def _sky(rng, pal, nstars=260):
    base = Image.fromarray(vgrad(pal["sky_top"], pal["sky_bot"]))
    blobs = []
    for _ in range(14):
        x = rng.uniform(0, W)
        y = rng.uniform(0, H * 0.62)
        blobs.append((x, y, rng.uniform(90, 260), rng.uniform(50, 150),
                      pal["neb"][rng.integers(0, len(pal["neb"]))], rng.uniform(0.25, 0.6)))
    base = add_layer(base, nebula_layer(rng, blobs))
    return base, star_list(rng, nstars)


def _glow_map_from(layer_rgba, blur=18):
    a = layer_rgba.split()[3].filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(a).astype(np.float32) / 255.0


def scene1(rng, pal):
    """Opening: traveller on a dune under a ringed planet, title ASTRAL AGE."""
    base, stars = _sky(rng, pal)
    paste(base, planet_layer(540, 300, 150, pal))
    paste(base, ground_layer(980, pal))
    trav = traveller_layer(360, 1080, 1.05, pal["cloak"], pal["rim"], pal["orb"])
    base = add_layer(base, rim_glow(trav, pal["rim"]))
    paste(base, trav)
    font = ImageFont.truetype(FONT_BOLD, 88)
    small = ImageFont.truetype(FONT_BOLD, 30)
    base = chrome_text(base, "ASTRAL AGE", font, 360, 1105, pal["chrome_top"], pal["chrome_bot"], pal["rim"])
    d = ImageDraw.Draw(base)
    sub = "A ONE-MINUTE PILOT"
    d.text((360 - d.textlength(sub, font=small) / 2, 1205), sub, font=small,
           fill=(220, 230, 255))
    glow = _glow_map_from(trav)
    return base, glow, stars, (1.00, 1.07, 360, 360)


def scene2(rng, pal):
    """The Crystal Arch: traveller walks toward a glowing arch of crystals."""
    base, stars = _sky(rng, pal)
    paste(base, crystal_layer(120, 1000, 560, 150, pal["crystal_top"], pal["crystal_bot"], pal["orb"]))
    paste(base, crystal_layer(600, 1000, 620, 170, pal["crystal_top"], pal["crystal_bot"], pal["orb"]))
    sig = sigil_layer(360, 480, 110, pal["sigil"])
    paste(base, sig)
    trav = traveller_layer(360, 1060, 0.8, pal["cloak"], pal["rim"], pal["orb"])
    base = add_layer(base, rim_glow(trav, pal["rim"]))
    paste(base, trav)
    glow = _glow_map_from(sig) * 0.8 + _glow_map_from(trav) * 0.5
    return base, np.clip(glow, 0, 1), stars, (1.02, 1.08, 340, 380)


def scene3(rng, pal):
    """The Touch: close-up, hand and staff orb near a giant igniting crystal."""
    base, stars = _sky(rng, pal, nstars=140)
    crys = crystal_layer(470, 1150, 720, 280, pal["crystal_top"], pal["crystal_bot"], pal["orb"])
    paste(base, crys)
    # extra facet lines so the crystal reads as faceted, not flat (interior only)
    d0 = ImageDraw.Draw(base)
    d0.line([(470, 430), (430, 1150)], fill=(255, 255, 255, 110), width=2)
    d0.line([(470, 430), (510, 1150)], fill=(255, 255, 255, 70), width=2)
    trav = traveller_layer(150, 1150, 1.25, pal["cloak"], pal["rim"], pal["orb"], staff=False)
    base = add_layer(base, rim_glow(trav, pal["rim"]))
    paste(base, trav)
    # reaching staff toward the crystal: a thin light line as in the other
    # shots, starting inside the cloak so it connects to the hand
    d = ImageDraw.Draw(base)
    d.line([(185, 918), (345, 802)], fill=(200, 180, 220, 255), width=5)
    d.ellipse([338, 792, 356, 810], fill=(200, 180, 220, 255))
    touch = glow_disc(40, pal["orb"])
    paste(base, touch, (332, 772))
    glow = _glow_map_from(crys)
    return base, np.clip(glow, 0, 1), stars, (1.00, 1.05, 360, 380)


def scene4(rng, pal):
    """The Sigil Wheel: traveller raises the staff, a giant sigil opens in the sky."""
    base, stars = _sky(rng, pal)
    sig = sigil_layer(360, 430, 250, pal["sigil"])
    glow_disc_img = glow_disc(300, pal["sigil"])
    paste(base, glow_disc_img, (60, 130))
    paste(base, sig)
    paste(base, ground_layer(1020, pal))
    trav = traveller_layer(360, 1120, 1.0, pal["cloak"], pal["rim"], pal["orb"], arm_up=True)
    base = add_layer(base, rim_glow(trav, pal["rim"]))
    paste(base, trav)
    glow = _glow_map_from(sig)
    return base, np.clip(glow, 0, 1), stars, (1.08, 1.00, 360, 360)


def scene5(rng, pal):
    """The Portal: a swirling neon vortex; the traveller steps toward it."""
    base, stars = _sky(rng, pal)
    # concentric vortex rings
    for k, (rr, col, wd) in enumerate([(380, pal["neb"][0], 14), (300, pal["neb"][1], 12),
                                       (220, pal["neb"][2], 10), (140, pal["sigil"], 8)]):
        ring = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ring)
        d.ellipse([360 - rr, 640 - rr, 360 + rr, 640 + rr], outline=col + (230,), width=wd)
        paste(base, ring.filter(ImageFilter.GaussianBlur(2)))
    # spiral arms so the vortex reads as swirling with depth, not flat rings
    spiral = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(spiral)
    for arm in range(3):
        pts = []
        for k in range(120):
            th = arm * 2 * math.pi / 3 + k / 120 * 3.2 * math.pi
            rr = 60 + (k / 120) * 300
            pts.append((360 + math.cos(th) * rr, 640 + math.sin(th) * rr * 0.92))
        sd.line(pts, fill=pal["neb"][arm % len(pal["neb"])] + (200,), width=10)
    paste(base, spiral.filter(ImageFilter.GaussianBlur(2)))
    core = glow_disc(150, (255, 255, 255))
    paste(base, core, (210, 490))
    trav = traveller_layer(360, 1180, 0.85, pal["cloak"], pal["rim"], pal["orb"])
    base = add_layer(base, rim_glow(trav, pal["rim"]))
    paste(base, trav)
    glow = np.zeros((H, W), dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    dd = np.sqrt((xx - 360) ** 2 + (yy - 640) ** 2)
    glow = np.clip(1 - dd / 420, 0, 1) ** 2
    return base, glow, stars, (1.00, 1.07, 360, 360)


def scene6(rng, pal):
    """The Star Temple: chrome columns, floating crystals, traveller small in frame."""
    base, stars = _sky(rng, pal)
    # chrome columns — slimmer, metallic, starting lower so the sky shows;
    # capitals and bases plus per-column brightness so they read as
    # architecture, not flat gold bars
    for ci, (cx, cw) in enumerate([(80, 56), (640, 56), (200, 40), (520, 40)]):
        bright = [1.0, 0.86, 1.08, 0.92][ci]
        col = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        mask = Image.new("L", (W, H), 0)
        ImageDraw.Draw(mask).rounded_rectangle([cx - cw // 2, 260, cx + cw // 2, 1280], radius=24, fill=255)
        grad = Image.fromarray(vgrad(pal["chrome_top"], pal["chrome_bot"])).convert("RGBA")
        ga = np.asarray(grad)
        m = np.asarray(mask)
        arr = np.zeros((H, W, 4), dtype=np.uint8)
        arr[..., :3] = np.clip(ga[..., :3].astype(np.float32) * bright, 0, 255).astype(np.uint8)
        arr[..., 3] = m
        col.alpha_composite(Image.fromarray(arr, "RGBA"))
        # metallic edge: bright right edge, dark left edge, thin inner highlight
        cd = ImageDraw.Draw(col)
        cd.line([(cx + cw // 2 - 3, 280), (cx + cw // 2 - 3, 1280)], fill=(255, 255, 255, 230), width=4)
        cd.line([(cx - cw // 2 + 3, 280), (cx - cw // 2 + 3, 1280)], fill=(20, 20, 50, 220), width=4)
        cd.line([(cx - cw // 6, 300), (cx - cw // 6, 1280)], fill=(255, 255, 255, 90), width=3)
        # capital (wider block at top) and base (wider block at bottom)
        for (y0, y1, wpad) in [(232, 296, 16), (1216, 1280, 12)]:
            cap = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            cmask = Image.new("L", (W, H), 0)
            ImageDraw.Draw(cmask).rounded_rectangle(
                [cx - cw // 2 - wpad, y0, cx + cw // 2 + wpad, y1], radius=10, fill=255)
            carr = np.zeros((H, W, 4), dtype=np.uint8)
            carr[..., :3] = np.clip(ga[..., :3].astype(np.float32) * bright, 0, 255).astype(np.uint8)
            carr[..., 3] = np.asarray(cmask)
            cap.alpha_composite(Image.fromarray(carr, "RGBA"))
            ccd = ImageDraw.Draw(cap)
            ccd.line([(cx - cw // 2 - wpad + 3, y0 + 4), (cx + cw // 2 + wpad - 3, y0 + 4)],
                     fill=(255, 255, 255, 200), width=3)
            col.alpha_composite(cap)
        paste(base, col)
    # floating crystals
    for (cx, cy, hh, ww) in [(360, 420, 150, 70), (260, 560, 110, 52), (470, 540, 120, 56)]:
        paste(base, crystal_layer(cx, cy + hh // 2, hh, ww, pal["crystal_top"], pal["crystal_bot"], pal["orb"]))
    # light beams
    beams = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bd = ImageDraw.Draw(beams)
    for x0 in (240, 360, 480):
        bd.polygon([(x0 - 40, 0), (x0 + 40, 0), (x0 + 90, 1280), (x0 - 90, 1280)],
                   fill=(255, 255, 255, 26))
    paste(base, beams)
    trav = traveller_layer(360, 1120, 0.7, pal["cloak"], pal["rim"], pal["orb"])
    base = add_layer(base, rim_glow(trav, pal["rim"]))
    paste(base, trav)
    glow = _glow_map_from(trav) * 0.6
    return base, np.clip(glow, 0, 1), stars, (1.02, 1.06, 380, 330)


def scene7(rng, pal):
    """The Star Heart: a huge faceted orb, held aloft on the traveller's staff."""
    base, stars = _sky(rng, pal)
    trav = traveller_layer(360, 1180, 1.25, pal["cloak"], pal["rim"], pal["orb"], arm_up=True)
    base = add_layer(base, rim_glow(trav, pal["rim"]))
    paste(base, trav)
    # the Heart sits on the staff tip (tip at 467, 892): a real, defined
    # faceted orb with a hard glowing edge, not a soft blur
    hx, hy, hr = 480, 760, 140
    rays = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rays)
    for k in range(12):
        a = math.pi * k / 6
        rd.line([(hx + math.cos(a) * (hr + 10), hy + math.sin(a) * (hr + 10)),
                 (hx + math.cos(a) * (hr + 190), hy + math.sin(a) * (hr + 190))],
                fill=pal["sigil"] + (170,), width=7)
    paste(base, rays.filter(ImageFilter.GaussianBlur(3)))
    paste(base, faceted_orb(hx, hy, hr, pal))
    glow = _glow_map_from(trav) * 0.5
    yy, xx = np.mgrid[0:H, 0:W]
    dd = np.sqrt((xx - hx) ** 2 + (yy - hy) ** 2)
    glow = np.clip(glow + np.clip(1 - dd / 500, 0, 1) ** 2, 0, 1)
    return base, glow, stars, (1.00, 1.05, 360, 360)


def scene8(rng, pal):
    """The Return: a closer dawn framing — the traveller holds the Star Heart
    against the horizon. No planet, no title: a different shot from shot 1."""
    base, stars = _sky(rng, pal, nstars=180)
    # dawn band across the horizon, much warmer than any earlier shot
    warm = nebula_layer(rng, [(360, 1010, 560, 170, pal["horizon"], 0.9),
                              (150, 1090, 320, 120, pal["horizon"], 0.7),
                              (590, 1070, 300, 110, (255, 120, 90), 0.6)], blur=110)
    base = add_layer(base, warm)
    # low dune ridge, closer than shot 1
    paste(base, ground_layer(1060, pal))
    trav = traveller_layer(360, 1150, 1.5, pal["cloak"], pal["rim"], pal["orb"], arm_up=True)
    base = add_layer(base, rim_glow(trav, pal["rim"]))
    paste(base, trav)
    # the Star Heart, held aloft on the staff tip (tip at 489, 805)
    paste(base, faceted_orb(510, 720, 100, pal))
    # sparkles around the Heart
    d = ImageDraw.Draw(base)
    for (sx, sy, sr) in [(390, 620, 4), (620, 620, 5), (590, 840, 4), (400, 860, 3)]:
        d.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(255, 255, 255, 255))
    glow = _glow_map_from(trav) * 0.5
    return base, np.clip(glow, 0, 1), stars, (1.05, 1.00, 360, 360)


SCENES = [scene1, scene2, scene3, scene4, scene5, scene6, scene7, scene8]


# ---------------------------------------------------------------- render
def render_shot_frames(scene, pal, nframes, rng):
    """Yield RGB frames (numpy HxWx3 uint8) for one shot."""
    base, glow, stars, (z0, z1, px0, px1) = scene(rng, pal)
    base_arr = np.asarray(base).astype(np.float32)
    glow_color = np.array(pal["orb"], dtype=np.float32)
    for f in range(nframes):
        t = f / max(1, nframes - 1)
        z = z0 + (z1 - z0) * t
        px = px0 + (px1 - px0) * t
        cw, ch = int(W / z), int(H / z)
        x0 = int(max(0, min(W - cw, px - cw / 2)))
        y0 = int(max(0, min(H - ch, H / 2 - ch / 2)))
        frame = base.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.LANCZOS)
        arr = np.asarray(frame).astype(np.float32)
        # glow pulse (cropped to the same window, resized like the frame)
        pulse = 0.75 + 0.25 * math.sin(2 * math.pi * (f / nframes) * 1.5)
        g = Image.fromarray((np.clip(glow, 0, 1) * 255).astype(np.uint8)).crop(
            (x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.LANCZOS)
        garr = np.asarray(g).astype(np.float32) / 255.0
        arr = arr + garr[..., None] * pulse * 0.55 * glow_color
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        # twinkling stars
        d = ImageDraw.Draw(img)
        tt = f / FPS
        for (sx, sy, sr, sb, ph) in stars:
            b = sb * (0.55 + 0.45 * math.sin(2 * math.pi * tt * 0.7 + ph))
            v = int(255 * b)
            r = max(1, sr)
            d.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(v, v, min(255, v + 20)))
        yield np.asarray(img)


def make_audio(path):
    """Original synth pad: layered sines + soft noise, 60 s, AAC."""
    filt = (
        "[0:a]volume=0.50,tremolo=f=0.10:d=0.6[a0];"
        "[1:a]volume=0.30,tremolo=f=0.20:d=0.6[a1];"
        "[2:a]volume=0.25,tremolo=f=0.15:d=0.6[a2];"
        "[3:a]volume=0.14,tremolo=f=0.30:d=0.5[a3];"
        "[4:a]volume=0.05,lowpass=f=320[a4];"
        "[a0][a1][a2][a3][a4]amix=inputs=5:normalize=0,volume=0.7,"
        "afade=t=in:st=0:d=2,afade=t=out:st=58:d=2[aout]"
    )
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "lavfi", "-i", "sine=frequency=55:duration=60",
           "-f", "lavfi", "-i", "sine=frequency=110:duration=60",
           "-f", "lavfi", "-i", "sine=frequency=164.81:duration=60",
           "-f", "lavfi", "-i", "sine=frequency=220:duration=60",
           "-f", "lavfi", "-i", "anoisesrc=color=pink:duration=60:seed=20261207",
           "-filter_complex", filt, "-map", "[aout]",
           "-c:a", "aac", "-b:a", "128k", path]
    subprocess.run(cmd, check=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--palette", default="B", choices=["A", "B"])
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    pal = PALETTES[args.palette]
    rng = np.random.default_rng(20261207)
    os.makedirs(args.out, exist_ok=True)
    if args.test:
        testdir = os.path.join(args.out, "test_frames")
        os.makedirs(testdir, exist_ok=True)
        for i, fn in enumerate(SCENES):
            for j, fr in enumerate(render_shot_frames(fn, pal, 180, rng)):
                if j == 90:
                    Image.fromarray(fr).save(os.path.join(testdir, f"shot{i+1}.png"))
                    print(f"shot {i+1} test frame saved")
                    break
        return
    audio = os.path.join(args.out, "audio.m4a")
    make_audio(audio)
    video = os.path.join(args.out, "video.mp4")
    enc = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-",
           "-i", audio,
           "-vf", "scale=1080:1920:flags=lanczos",
           "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
           "-t", str(DUR), video]
    proc = subprocess.Popen(enc, stdin=subprocess.PIPE)
    total = 0
    for i, fn in enumerate(SCENES):
        for fr in render_shot_frames(fn, pal, int(SHOT * FPS), rng):
            proc.stdin.write(fr.astype(np.uint8).tobytes())
            total += 1
        print(f"shot {i+1}/8 encoded ({total} frames)")
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed: {proc.returncode}")
    print(f"wrote {video} ({total} frames)")


if __name__ == "__main__":
    main()
