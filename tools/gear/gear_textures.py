"""Tiling textures for the tactical gear: multicam-style camo, OCP-layout camo in red/black (plate carrier, drop pouches), camo with MOLLE webbing rows,
black nylon webbing, black cordura (pack shoulder straps), black hardware, plus weathered/battle-damaged *_worn
variants for the plate carrier and packs. Writes textures/gear/*.png, addon/materials/signalshock/gear/*.vtf + .vmt."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
from vtflib import write_vtf, write_vtf_rgba  # noqa: E402

OUT_PNG = ROOT / "textures/gear"
OUT_MAT = ROOT / "addon/materials/signalshock/gear"
S = 512
TEMPLATE_HDR = ROOT / "textures/original/armor.hdr"


def pnoise(rng, size, scale, aniso=1.0):
    """Periodic smooth noise in [0,1]: white noise low-passed in the Fourier domain (tiles seamlessly)."""
    f = np.fft.fftfreq(size)
    fx, fy = np.meshgrid(f, f)
    k = np.sqrt((fx * aniso) ** 2 + (fy / aniso) ** 2)
    filt = np.exp(-(k * scale) ** 2 * 6)
    n = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((size, size))) * filt))
    return (n - n.min()) / (n.max() - n.min())


def fbm(rng, size, scale, octaves=4, aniso=1.0):
    out = np.zeros((size, size)); a = 1.0; t = 0
    for o in range(octaves):
        out += a * pnoise(rng, size, scale / 2 ** o, aniso); t += a; a *= 0.5
    out /= t
    return (out - out.min()) / (out.max() - out.min())


def camo(rng):
    """Multicam-like: tan base, olive/brown mid blotches, dark brown branches, sparse light specks."""
    base = np.array([152, 134, 102], float)
    img = np.ones((S, S, 3)) * base
    layers = [  # colour, scale, threshold
        (np.array([176, 162, 124]), 60, 0.62),
        (np.array([118, 112, 76]), 46, 0.60),
        (np.array([108, 86, 60]), 38, 0.63),
        (np.array([84, 68, 50]), 22, 0.70),
        (np.array([198, 190, 160]), 12, 0.80),
    ]
    for col, sc, thr in layers:
        n = fbm(rng, S, sc, 4, aniso=1.6)
        m = np.clip((n - thr) / 0.02, 0, 1)[..., None]
        img = img * (1 - m) + col * m
    # fabric weave + grime
    weave = (np.sin(np.arange(S) * np.pi / 2.0)[None, :] * np.sin(np.arange(S) * np.pi / 2.0)[:, None]) * 4
    img += weave[..., None]
    img *= (0.85 + 0.15 * fbm(rng, S, 90, 3))[..., None]
    img += rng.standard_normal((S, S, 1)) * 3
    return img


def body_red():
    """The body's red: median of the helmet's red-paint texels (paint_body.py paints the body from the same texels)."""
    ht = np.asarray(Image.open(ROOT / "textures/helmet.png").convert("RGB")).astype(np.float32)
    r, g, b = ht[..., 0], ht[..., 1], ht[..., 2]
    return np.median(ht[((r - b) > 35) & (g / np.maximum(r, 1) < 0.5)], 0)


def ocp(rng):
    """OCP (Scorpion W2) layout recoloured to the shock-trooper scheme: body-red base, large lighter-red
    blobs, black blobs, thin black branches and small light-red specks."""
    red = body_red()
    light = np.array([150, 44, 34], float)       # lighter red
    black = np.array([24, 22, 22], float)
    img = np.ones((S, S, 3)) * red
    layers = [  # colour, scale, threshold, anisotropy (<1 = elongated vertically)
        (light, 130, 0.57, 0.82),
        (black, 105, 0.59, 0.8),
        (red, 85, 0.61, 0.82),                   # body red cut back into the light/black shapes
        (black, 60, 0.67, 0.78),
    ]
    for col, sc, thr, an in layers:
        n = fbm(rng, S, sc, 3, aniso=an)              # 3 octaves: rounder blobs with less fine fringe
        m = np.clip((n - thr) / 0.01, 0, 1)[..., None]
        img = img * (1 - m) + col * m
    # black branches: thin ridges of a mid-scale noise, kept only in patches
    r = 1 - np.abs(2 * fbm(rng, S, 48, 3, aniso=0.8) - 1)
    keep = np.clip((fbm(rng, S, 90, 3) - 0.48) / 0.05, 0, 1)
    m = (np.clip((r - 0.95) / 0.02, 0, 1) * keep)[..., None]
    img = img * (1 - m) + black * m
    # small light-red specks
    m = np.clip((fbm(rng, S, 14, 3, aniso=0.85) - 0.82) / 0.015, 0, 1)[..., None]
    img = img * (1 - m) + light * 1.1 * m
    weave = (np.sin(np.arange(S) * np.pi / 2.0)[None, :] * np.sin(np.arange(S) * np.pi / 2.0)[:, None]) * 3
    img += weave[..., None]
    img *= (0.86 + 0.14 * fbm(rng, S, 90, 3))[..., None]
    img += rng.standard_normal((S, S, 1)) * 2.5
    return img


def molle(camo_img, rng, k=1.0):
    """1" webbing rows with 1" gaps (tile = 6 units -> 3 rows), bar-tacked every 1.5 units (4 columns).
    k scales the row shading/tacks/seams (high-contrast camo gets blocky with full-strength shading)."""
    img = camo_img.copy()
    y = np.arange(S); x = np.arange(S)
    per = S / 3
    yy = (y % per) / per                       # 0..1 within a row period
    band = ((yy > 0.08) & (yy < 0.5)).astype(float)
    band_soft = np.clip(np.minimum(yy - 0.08, 0.5 - yy) / 0.02, 0, 1) * band
    web = camo_img * (1 - 0.08 * k) + np.array([6, 4, 2]) * k
    img = img * (1 - band_soft[:, None, None]) + web * band_soft[:, None, None]
    # shadow under each row, highlight on its top edge
    sh = np.exp(-((yy - 0.53) / 0.025) ** 2) * 0.35 * k
    hi = np.exp(-((yy - 0.09) / 0.015) ** 2) * 0.12 * k
    img *= (1 - sh + hi)[:, None, None]
    # bar tacks (stitch columns) across the rows
    colp = S / 4
    xx = (x % colp) / colp
    tack = (np.abs(xx - 0.5) < 0.012).astype(float)
    img *= 1 - 0.35 * k * (tack[None, :] * band[:, None])[..., None]
    # seam lines along the row edges
    seam = (np.abs(yy - 0.11) < 0.004) | (np.abs(yy - 0.47) < 0.004)
    img *= 1 - 0.18 * k * seam[:, None, None]
    return img


def webbing(rng):
    """Black nylon webbing: u along the strap (tiles), v across (0..1: edges darker, with stitching)."""
    col = np.array([40, 39, 38], float)
    img = np.ones((S, S, 3)) * col
    y = np.arange(S) / S
    ribs = np.sin(np.arange(S) * np.pi / 1.5) * 3
    img += ribs[None, :, None]
    edge = np.clip(np.minimum(y, 1 - y) / 0.08, 0, 1)
    img *= (0.78 + 0.22 * edge)[:, None, None]
    stitch = ((np.abs(y - 0.14) < 0.006) | (np.abs(y - 0.86) < 0.006))[:, None] & ((np.arange(S) % 12) < 7)[None, :]
    img *= 1 - 0.25 * stitch[..., None]
    img *= (0.88 + 0.12 * fbm(rng, S, 70, 3))[..., None]
    img += rng.standard_normal((S, S, 1)) * 2.5
    return img


def black_fabric(rng):
    """Black cordura (padded shoulder straps)."""
    img = np.ones((S, S, 3)) * np.array([36, 35, 34], float)
    weave = (np.sin(np.arange(S) * np.pi / 2.0)[None, :] * np.sin(np.arange(S) * np.pi / 2.0)[:, None]) * 3
    img += weave[..., None]
    img *= (0.88 + 0.2 * fbm(rng, S, 60, 3))[..., None]
    img += rng.standard_normal((S, S, 1)) * 1.5
    return img


def nylon(rng):
    """Black 500D nylon (replaces the camo when SCHEME = "black")."""
    img = np.ones((S, S, 3)) * np.array([46, 45, 44], float)
    weave = (np.sin(np.arange(S) * np.pi / 2.0)[None, :] * np.sin(np.arange(S) * np.pi / 2.0)[:, None]) * 3
    img += weave[..., None]
    img *= (0.86 + 0.22 * fbm(rng, S, 70, 3))[..., None]
    img += rng.standard_normal((S, S, 1)) * 1.8
    return img


REPUBLIC_SRC = ROOT / "textures/reference/emblem_republic_cog.jpg"
ARMOR_RED = (60, 19, 11)       # the armour's red paint (median of the red texels of textures/armor.png / helmet.png)
CAP_EMBLEM_RED = (165, 45, 36) # lighter red for the patrol cap's emblem, so it reads on the black cap


def republic_decal(rng, n=512, wear=True, rgb=ARMOR_RED):
    """Galactic Republic emblem (textures/reference/emblem_republic_cog.jpg) in the armour's red as an alpha-tested
    decal (RGBA): alpha from the image's redness (the white background cut away), upscaled smoothly so the alpha-test
    edge is clean; colour ARMOR_RED everywhere (mips don't fringe) with the source's embossed shading kept faintly."""
    from PIL import ImageFilter
    src = np.asarray(Image.open(REPUBLIC_SRC).convert("RGB").resize((n, n), Image.BICUBIC), float)
    red = src[..., 0] - (src[..., 1] + src[..., 2]) / 2
    a = Image.fromarray(np.clip(red * 2, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0))
    a = np.clip((np.asarray(a, float) - 100) * 2.5 + 128, 0, 255)
    lum = src @ np.array([0.3, 0.5, 0.2])
    inside = a > 128
    shade = np.clip(lum / max(np.median(lum[inside]), 1), 0.8, 1.2) if inside.any() else np.ones_like(lum)
    shade = np.where(inside, 1 + (shade - 1) * 0.5, 1)
    col = np.array(rgb, float)[None, None] * shade[..., None] * (0.92 + 0.16 * fb(rng, n, n, 40, 3))[..., None]
    if wear:                                   # paint chipped and scuffed away in places, like the rest of the worn kit
        keep = 1 - np.clip((fb(rng, n, n, 6, 3) - 0.7) / 0.04, 0, 1) * np.clip((fb(rng, n, n, 60, 2) - 0.35) / 0.2, 0, 1)
        scr = wrapped_mask(n, n, lambda d, ox, oy: [d.line([tuple(p), tuple(p + q)], fill=255, width=2)
                                                    for p, q in zip(rng.random((10, 2)) * n, rng.normal(0, 30, (10, 2)))], wrap=False)
        a = a * keep * (1 - scr)
        col = mix(col, DUST, np.clip((fb(rng, n, n, 80, 3) - 0.55) / 0.4, 0, 1) * 0.2)
    return np.concatenate([col, a[..., None]], -1)


def grenade(rng):
    """Olive drab painted steel (frag grenade body): matte, a little worn."""
    img = np.ones((S, S, 3)) * np.array([72, 76, 50], float)
    img *= (0.88 + 0.2 * fbm(rng, S, 50, 3))[..., None]
    wear = fbm(rng, S, 14, 3) > 0.78
    img[wear] = img[wear] * 0.6 + np.array([60, 58, 54]) * 0.4
    img += rng.standard_normal((S, S, 1)) * 2
    return img


def hardware(rng):
    img = np.ones((S, S, 3)) * np.array([38, 37, 35], float)
    img *= (0.85 + 0.3 * fbm(rng, S, 40, 3))[..., None]
    img += rng.standard_normal((S, S, 1)) * 2
    return img


TAPES = {"gear_tape_rascal": "RASCAL", "gear_tape_gar": "G.A.R."}
FONT = "C:/Windows/Fonts/arialbd.ttf"
SCHEME = "black"            # "black": all gear black nylon; "camo": the red OCP camo (body-red scheme)              # block lettering (Arial Bold)


def name_tape(text, rng, w=512, h=128):
    """Black name tape (twill weave, darker stitched border) with white block lettering, filling the whole texture."""
    from PIL import ImageDraw, ImageFont
    img = np.ones((h, w, 3)) * np.array([22, 22, 23], float)
    img += (np.sin(np.arange(w) * np.pi / 1.5)[None, :] * np.sin(np.arange(h) * np.pi / 1.5)[:, None] * 3)[..., None]
    yy, xx = np.mgrid[0:h, 0:w]
    border = (np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)) < 7)
    img[border] *= 0.6
    stitch = (np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)) == 9) & (((xx + yy) % 10) < 6)
    img[stitch] = [58, 58, 60]
    # lettering: rendered large, fitted to the tape with a margin, slightly soft like embroidery
    font = ImageFont.truetype(FONT, 200)
    big = Image.new("L", (w * 4, h * 4), 0)
    d = ImageDraw.Draw(big)
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=font)
    tw, th = x1 - x0, y1 - y0
    sc = min((w * 4 * 0.84) / tw, (h * 4 * 0.6) / th)
    font = ImageFont.truetype(FONT, int(200 * sc))
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=font)
    d.text(((w * 4 - (x1 - x0)) / 2 - x0, (h * 4 - (y1 - y0)) / 2 - y0), text, fill=255, font=font)
    a = np.asarray(big.resize((w, h), Image.LANCZOS), float)[..., None] / 255
    white = np.array([232, 232, 228], float) + rng.standard_normal((h, w, 1)) * 4
    img = img * (1 - a) + white * a
    img += rng.standard_normal((h, w, 1)) * 2
    return img


CAP_TAPE_TEXT = "RASCAL"


def cap_tape(rng, w=512, h=128):
    """Name tape for the back of the patrol cap: black tape like the plate carrier's (twill, darker stitched border),
    the lettering in the cap emblem's red (CAP_EMBLEM_RED)."""
    img = name_tape(CAP_TAPE_TEXT, rng, w, h)
    white = np.array([232, 232, 228], float)
    a = np.clip((img.mean(-1, keepdims=True) - 70) / (white.mean() - 70), 0, 1)     # the lettering's coverage
    red = np.array(CAP_EMBLEM_RED, float) * (1 + rng.standard_normal((h, w, 1)) * 0.02)
    return img * (1 - a) + red * a


# ---------------------------------------------------------------- weathering / battle damage (plate carrier + packs)
# build_gear.worn() points the carrier and pack meshes at the *_worn materials. Fabric textures are 2x2 tiles of the
# clean pattern (webbing 2x1 along the strap), so each damage layout covers 16x16 units before it repeats.
WORN_FABRIC = ("gear_ocp", "gear_ocp_molle", "gear_camo", "gear_molle", "gear_black")
DUST = np.array([124, 112, 92], float)       # dry dust / dried mud (light tan-grey: reads on black nylon)
MUD = np.array([78, 66, 50], float)
CHAR = np.array([14, 12, 11], float)          # charred core of a blaster scorch
SINGE = np.array([92, 58, 36], float)         # singed brown halo
FIBER = np.array([104, 100, 94], float)       # frayed / abraded fibres
THREAD = np.array([122, 126, 88], float)        # OD field-repair thread
METAL = np.array([128, 124, 116], float)      # bare metal under chipped hardware paint
SCORCH_N, TEAR_N, NICK_N = 5, 4, 14           # per worn fabric texture (16x16 units)


def red_paint_tex(rng, n=512):
    """Hard painted plates in the armour's red (ARMOR_RED: the kama's thigh pouches): mottled paint, fine scratches,
    small dark chips and a little dust, like the body's worn red. Tileable."""
    img = np.ones((n, n, 3)) * np.array(ARMOR_RED, float)
    img *= (0.82 + 0.36 * fb(rng, n, n, 60, 4))[..., None]                              # mottle
    scr = pn(rng, n, n, 1.2, aniso=14)                                                   # thin scratches along u
    img = mix(img, np.array(ARMOR_RED, float) * 1.9, np.clip((scr - 0.86) / 0.06, 0, 1) * 0.5)
    chip = fb(rng, n, n, 6, 3)
    img = mix(img, (26, 22, 20), np.clip((chip - 0.84) / 0.04, 0, 1) * 0.85)           # chipped to the dark base
    img = mix(img, DUST, np.clip((fb(rng, n, n, 90, 3) - 0.6) / 0.4, 0, 1) * 0.25)
    img += rng.standard_normal((n, n, 1)) * 1.5
    return img


def pn(rng, h, w, scale, aniso=1.0):
    """pnoise for any (h, w): periodic smooth noise in [0,1]."""
    fy = np.fft.fftfreq(h)[:, None]; fx = np.fft.fftfreq(w)[None, :]
    k = np.sqrt((fx * aniso) ** 2 + (fy / aniso) ** 2)
    n = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((h, w))) * np.exp(-(k * scale) ** 2 * 6)))
    return (n - n.min()) / (n.max() - n.min())


def fb(rng, h, w, scale, octaves=4, aniso=1.0):
    out = np.zeros((h, w)); a = 1.0; t = 0
    for o in range(octaves):
        out += a * pn(rng, h, w, scale / 2 ** o, aniso); t += a; a *= 0.5
    out /= t
    return (out - out.min()) / (out.max() - out.min())


def mix(img, col, a):
    a = np.clip(a, 0, 1)[..., None]
    return img * (1 - a) + np.asarray(col, float) * a


def wrapped_mask(h, w, draw_fn, wrap=True):
    """Float mask [0,1] from PIL drawing; draw_fn(draw, ox, oy) is called at every tile offset so shapes wrap."""
    from PIL import ImageDraw
    im = Image.new("L", (w, h), 0); d = ImageDraw.Draw(im)
    offs = [(ox, oy) for ox in (-w, 0, w) for oy in (-h, 0, h)] if wrap else [(0, 0)]
    for ox, oy in offs:
        draw_fn(d, ox, oy)
    return np.asarray(im, float) / 255


def wdelta(h, w, cx, cy, wrap=True):
    y, x = np.mgrid[0:h, 0:w].astype(float)
    dx, dy = x - cx, y - cy
    if wrap:
        dx = (dx + w / 2) % w - w / 2; dy = (dy + h / 2) % h - h / 2
    return dx, dy


def blur(m, r):
    from PIL import ImageFilter
    return np.asarray(Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r)), float) / 255


def scorch(img, rng, cx, cy, length, width, ang, hole=False, wrap=True):
    """Blaster graze: elongated soot shadow, singed brown halo, charred core; optionally burnt through with a melted lip."""
    h, w = img.shape[:2]
    dx, dy = wdelta(h, w, cx, cy, wrap)
    c, s_ = np.cos(ang), np.sin(ang)
    a, b = dx * c + dy * s_, -dx * s_ + dy * c
    a = np.where(a < 0, a * 0.6, a)                          # comet shape: tail on the +a side
    n = pn(rng, h, w, 10) - 0.5
    r = np.sqrt((a / length) ** 2 + (b / width) ** 2) * (1 + 0.55 * n)
    img = img * (1 - 0.55 * np.clip(1 - r / 2.4, 0, 1) ** 1.5)[..., None]          # soot
    img = mix(img, SINGE, 0.55 * np.exp(-((r - 1.05) / 0.28) ** 2))                 # singed ring
    img = mix(img, CHAR, np.clip((1.0 - r) / 0.25, 0, 1) * 0.92)                    # char
    gloss = np.clip((pn(rng, h, w, 4) - 0.62) / 0.08, 0, 1) * np.clip((0.8 - r) / 0.2, 0, 1)
    img = mix(img, [40, 36, 34], gloss * 0.6)                                       # melted, glossy nylon
    if hole:
        img = mix(img, [62, 54, 46], np.exp(-((r - 0.5) / 0.08) ** 2) * 0.85)      # melted lip
        img = mix(img, [5, 4, 4], np.clip((0.44 - r) / 0.05, 0, 1))                 # burnt through
    return img


def tear(img, rng, h, w, n, len_rng, wrap=True, repair_p=0.5):
    """Rips: jagged dark gap, frayed light fibres along it; some closed with zig-zag field-repair stitching."""
    for _ in range(n):
        p0 = rng.random(2) * [w, h]; ang = rng.random() * np.pi
        L = rng.uniform(*len_rng); k = max(4, int(L / 6))
        pts = [p0]
        for i in range(k):
            ang += rng.normal(0, 0.25)
            pts.append(pts[-1] + np.array([np.cos(ang), np.sin(ang)]) * L / k)
        pts = np.array(pts)
        repaired = rng.random() < repair_p
        gw = 2 if repaired else int(rng.integers(3, 6))
        gap = wrapped_mask(h, w, lambda d, ox, oy: d.line([tuple(q + [ox, oy]) for q in pts], fill=255, width=gw), wrap)
        fray = wrapped_mask(h, w, lambda d, ox, oy: d.line([tuple(q + [ox, oy]) for q in pts], fill=255, width=gw + 12), wrap)
        fray = blur(fray, 2.0) * (1 - gap) * np.clip((pn(rng, h, w, 1.5) - 0.25) / 0.4, 0, 1)
        img = mix(img, FIBER, fray * 0.7)
        img = img * (1 - 0.35 * blur(gap, 3) * (1 - gap))[..., None]      # shadow of the curled edges
        img = mix(img, [6, 5, 5], gap * 0.95)
        if repaired:
            def stitches(d, ox, oy):
                for i in range(len(pts) - 1):
                    a, b = pts[i], pts[i + 1]; t = (b - a) / max(np.linalg.norm(b - a), 1e-6); q = np.array([-t[1], t[0]])
                    for f in np.arange(0, 1, 0.34):
                        m = a + (b - a) * f; sgn = 1 if int(f * 3) % 2 == 0 else -1
                        d.line([tuple(m + q * 6 * sgn + [ox, oy]), tuple(m - q * 6 * sgn + t * 2 + [ox, oy])], fill=255, width=2)
            img = mix(img, THREAD, wrapped_mask(h, w, stitches, wrap) * 0.85)
    return img


def scratches(img, rng, n, length, col, alpha, width=1, wrap=True):
    h, w = img.shape[:2]
    def draw(d, ox, oy):
        for p, a, L in zip(pts, angs, lens):
            q = np.array([np.cos(a), np.sin(a)]) * L
            d.line([tuple(p + [ox, oy]), tuple(p + q + [ox, oy])], fill=int(rng.uniform(0.4, 1) * 255), width=width)
    pts = rng.random((n, 2)) * [w, h]; angs = rng.normal(rng.random() * np.pi, 0.5, n); lens = rng.uniform(*length, n)
    return mix(img, col, wrapped_mask(h, w, draw, wrap) * alpha)


def weather_fabric(img, rng, scorches=SCORCH_N, tears=TEAR_N, nicks=NICK_N, wrap=True):
    h, w = img.shape[:2]
    lift = np.clip((fb(rng, h, w, 260, 3) - 0.45) / 0.4, 0, 1) * 0.35                 # sun-faded, washed-out patches
    img = img * (1 + lift)[..., None] + (np.array([6, 4, 2]) * lift[..., None])
    img *= (0.78 + 0.22 * fb(rng, h, w, 90, 4))[..., None]                            # grime / oil
    grain = 0.55 + 0.45 * pn(rng, h, w, 1.5)                                         # dust caught in the weave
    img = mix(img, DUST, np.clip((fb(rng, h, w, 120, 4) - 0.5) / 0.35, 0, 1) ** 1.5 * 0.3 * grain)
    spl = np.clip((fb(rng, h, w, 7, 2) - 0.74) / 0.05, 0, 1) * np.clip((fb(rng, h, w, 200, 3) - 0.62) / 0.1, 0, 1)
    img = mix(img, MUD * 1.15, spl * 0.45)                                           # dried mud spatter
    img = mix(img, MUD, np.clip((fb(rng, h, w, 60, 3) - 0.7) / 0.08, 0, 1) * 0.35)   # mud smears
    for an in (5.0, 0.2):                                                            # abrasion scuffs
        sc = np.clip((fb(rng, h, w, 30, 3, aniso=an) - 0.68) / 0.1, 0, 1) * np.clip((fb(rng, h, w, 150, 2) - 0.5) / 0.15, 0, 1)
        img = mix(img, FIBER, sc * 0.22 * (0.5 + 0.5 * pn(rng, h, w, 1.2)))
    img = scratches(img, rng, 40, (5, 14), FIBER, 0.2, wrap=wrap)              # snags / lint
    for i in range(scorches):
        L = rng.uniform(22, 70)
        img = scorch(img, rng, *(rng.random(2) * [w, h]), L, L * rng.uniform(0.3, 0.55), rng.random() * np.pi,
                     hole=rng.random() < 0.45, wrap=wrap)
    img = tear(img, rng, h, w, tears, (35, 110), wrap)
    img = tear(img, rng, h, w, nicks, (8, 18), wrap, repair_p=0.0)                   # small cuts / nicks
    img += rng.standard_normal((h, w, 1)) * 2
    return img


def weather_webbing(img, rng):
    """Webbing (u along the strap = x, v across = y): faded, dusty, frayed and nicked edges, small scorches."""
    h, w = img.shape[:2]
    y = (np.arange(h) / h)[:, None]
    lift = np.clip((fb(rng, h, w, 200, 3) - 0.45) / 0.4, 0, 1) * 0.3
    img = img * (1 + lift)[..., None]
    img = mix(img, DUST, np.clip((fb(rng, h, w, 90, 4, aniso=3) - 0.5) / 0.35, 0, 1) * 0.26 * (0.55 + 0.45 * pn(rng, h, w, 1.5)))
    edge = np.clip(1 - np.minimum(y, 1 - y) / 0.09, 0, 1)                            # fraying along both edges
    fz = np.clip((fb(rng, h, w, 6, 3, aniso=4) - 0.45) / 0.3, 0, 1)
    img = mix(img, FIBER, edge * fz * 0.55)
    img = mix(img, FIBER, np.clip((fb(rng, h, w, 25, 3, aniso=5) - 0.74) / 0.1, 0, 1) * 0.2)   # scuffs along the strap
    for _ in range(10):                                                              # nicks cut into the edges
        cx = rng.random() * w; top = rng.random() < 0.5; d = rng.uniform(0.03, 0.07) * h
        dx, dy = wdelta(h, w, cx, 0 if top else h - 1)
        m = np.clip(1 - np.sqrt((dx / rng.uniform(3, 7)) ** 2 + (dy / d) ** 2), 0, 1)
        img = mix(img, FIBER, np.clip(m * 4, 0, 1) * 0.5); img = mix(img, [8, 7, 7], np.clip(m * 6 - 2.5, 0, 1))
    for _ in range(3):
        L = rng.uniform(18, 40)
        img = scorch(img, rng, rng.random() * w, rng.uniform(0.2, 0.8) * h, L, L * 0.45, rng.normal(0, 0.3))
    img *= (0.82 + 0.18 * fb(rng, h, w, 70, 3))[..., None]
    return img


def weather_hardware(img, rng):
    """Black-painted buckles/hardware: chipped paint showing bare metal, bright scratches, dust in the recesses."""
    h, w = img.shape[:2]
    chip = np.clip((fb(rng, h, w, 7, 3) - 0.72) / 0.04, 0, 1) * np.clip((fb(rng, h, w, 80, 2) - 0.45) / 0.2, 0, 1)
    img = mix(img, [20, 19, 18], blur(chip, 1.2) * 0.6)                              # dark rim round each chip
    img = mix(img, METAL * (0.8 + 0.3 * pn(rng, h, w, 3))[..., None], chip)
    img = scratches(img, rng, 70, (6, 30), METAL, 0.4)
    img = mix(img, DUST, np.clip((fb(rng, h, w, 60, 3) - 0.55) / 0.3, 0, 1) * 0.35)
    return img


def weather_tape(img, rng):
    """Name tape: faded, dusty, grubby lettering, frayed border, a blaster singe at one end (not tiled: no wrap)."""
    h, w = img.shape[:2]
    lum = img.mean(-1)
    img = mix(img, [180, 170, 150], (lum > 120) * np.clip((fb(rng, h, w, 30, 3) - 0.35) / 0.4, 0, 1) * 0.55)  # grubby white
    img = weather_fabric(img, rng, scorches=0, tears=0, nicks=3, wrap=False)
    yy, xx = np.mgrid[0:h, 0:w]
    edge = np.clip(1 - np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)) / 6, 0, 1)
    img = mix(img, FIBER, edge * np.clip((pn(rng, h, w, 2) - 0.4) / 0.3, 0, 1) * 0.7)
    end = rng.random() < 0.5
    return scorch(img, rng, w * (0.06 if end else 0.94), h * rng.uniform(0.3, 0.7), 34, 18, rng.normal(0, 0.4), wrap=False)


def weather_decal(rgba, rng):
    """Printed emblem: chipped and scuffed away in places, dirtied (alpha is cut, colour stays light so mips don't darken)."""
    h, w = rgba.shape[:2]
    out = rgba.copy()
    keep = 1 - np.clip((fb(rng, h, w, 6, 3) - 0.68) / 0.04, 0, 1) * np.clip((fb(rng, h, w, 60, 2) - 0.3) / 0.2, 0, 1)
    scr = wrapped_mask(h, w, lambda d, ox, oy: [d.line([tuple(p), tuple(p + q)], fill=255, width=2)
                                                for p, q in zip(rng.random((14, 2)) * [w, h], rng.normal(0, 30, (14, 2)))], wrap=False)
    out[..., 3] *= keep * (1 - scr)
    out[..., :3] = mix(out[..., :3], [196, 186, 166], fb(rng, h, w, 40, 3) * 0.6)
    return out


PATCH_SRC = ROOT / "textures/reference/patch_airborne.png"


def patch_airborne(rng, w=512, h=1024):
    """Shoulder unit patch (AIRBORNE tab over the eagle shield) from the reference image, as an alpha-tested RGBA decal:
    the white background (flood-filled from the borders) is cut out, the image upscaled to w x h (the patch mesh restores
    the aspect), patch colours bled into the cut-out texels so mips don't fringe white, plus a twill weave and dust."""
    from PIL import ImageDraw, ImageFilter
    src = Image.open(PATCH_SRC).convert("RGB")
    sw, sh = src.size
    # background: near-white texels connected to the border
    near_white = (np.asarray(src, float).min(-1) > 225).astype(np.uint8) * 255
    m = Image.fromarray(near_white).convert("L")
    pad = Image.new("L", (sw + 2, sh + 2), 255); pad.paste(m, (1, 1))
    ImageDraw.floodfill(pad, (0, 0), 128, thresh=0)
    bg = (np.asarray(pad)[1:-1, 1:-1] == 128)
    alpha = Image.fromarray(((~bg) * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC).filter(ImageFilter.GaussianBlur(1.5))
    a = np.clip((np.asarray(alpha, float) - 128) * 3 + 128, 0, 255)
    return finish_patch(rng, src, a, w, h)


def finish_patch(rng, src, a, w, h):
    """Patch colours (src resized to w x h) bled into the cut-out texels so mips don't fringe, twill weave, dust;
    RGBA with alpha a."""
    col = np.asarray(src.resize((w, h), Image.LANCZOS), float)
    fg = a > 200
    for _ in range(40):                                  # bleed the patch colours outward over the background
        acc = np.zeros_like(col); cnt = np.zeros((h, w))
        for dy, dx in ((0, 3), (0, -3), (3, 0), (-3, 0)):
            sm = np.roll(np.roll(fg, dy, 0), dx, 1)
            acc += np.roll(np.roll(col, dy, 0), dx, 1) * sm[..., None]; cnt += sm
        new = (cnt > 0) & ~fg
        col[new] = acc[new] / cnt[new][:, None]; fg = fg | new
    col[~fg] = col[a > 200].mean(0)                   # anything the bleed didn't reach
    weave = (np.sin(np.arange(w) * np.pi / 1.5)[None, :] * np.sin(np.arange(h) * np.pi / 1.5)[:, None] * 4)[..., None]
    col = col + weave
    col = mix(col, DUST, np.clip((fb(rng, h, w, 80, 3) - 0.5) / 0.4, 0, 1) * 0.3)
    col *= (0.9 + 0.1 * fb(rng, h, w, 40, 3))[..., None]
    col += rng.standard_normal((h, w, 1)) * 2
    return np.concatenate([col, a[..., None]], -1)


TWD_SRC = ROOT / "textures/reference/patch_this_well_defend.png"


def patch_twd(rng, n=1024):
    """"THIS WE'LL DEFEND" round unit patch (user's picture) for both packs, alpha-tested: the black background around
    the patch (near-black texels flood-filled from the borders; the patch's own dark merrowed edge is lighter) cut out."""
    from PIL import ImageDraw, ImageFilter
    src = Image.open(TWD_SRC).convert("RGB")
    sw, sh = src.size
    soft = np.asarray(src.filter(ImageFilter.GaussianBlur(4)), float)      # the embroidery's dark stitches average out
    dark = (soft.max(-1) < 12).astype(np.uint8) * 255
    pad = Image.new("L", (sw + 2, sh + 2), 255); pad.paste(Image.fromarray(dark), (1, 1))
    ImageDraw.floodfill(pad, (0, 0), 128, thresh=0)
    bg = (np.asarray(pad)[1:-1, 1:-1] == 128)
    alpha = Image.fromarray(((~bg) * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(7))   # drop the blur's halo
    alpha = alpha.resize((n, n), Image.BICUBIC).filter(ImageFilter.GaussianBlur(1.2))
    a = np.clip((np.asarray(alpha, float) - 128) * 3 + 128, 0, 255)
    return finish_patch(rng, src, a, n, n)


# ---------------------------------------------------------------- thermal detonator (the grenade balls)
SELFILLUM = {"gear_thermal_panel"}             # RGBA, alpha = glow mask ($selfillum), not alpha-tested


def thermal(rng, w=1024, h=512):
    """Equirectangular shell texture (u = longitude, u 0.5 facing out; v = colatitude, 0 at the top): brushed silver,
    seam rings and staggered meridian seams on each hemisphere, pole caps, fasteners, scratches, grime and wear."""
    y, x = np.mgrid[0:h, 0:w].astype(float)
    lat = (0.5 - (y + 0.5) / h) * 180; lon = ((x + 0.5) / w - 0.5) * 360
    cl = np.maximum(np.cos(np.radians(lat)), 0.08)
    img = np.ones((h, w, 3)) * np.array([160, 163, 168], float)
    img *= (0.88 + 0.16 * pn(rng, h, w, 3, aniso=8))[..., None]                     # brushed (streaks along u)
    img *= (0.93 + 0.1 * fb(rng, h, w, 60, 3))[..., None]
    seam = np.zeros((h, w))
    for L0 in (40, -40, 66, -66, 82, -82):                                           # latitude seams / pole caps
        seam = np.maximum(seam, np.clip(1 - np.abs(lat - L0) / 0.55, 0, 1))
    for hemi, off in ((1, 0), (-1, 45)):                                             # meridian seams, staggered
        for m0 in np.arange(-180, 180, 90) + off:
            dl = ((lon - m0 + 180) % 360 - 180) * cl
            on = (lat * hemi > 12) & (lat * hemi < 66)
            seam = np.maximum(seam, np.clip(1 - np.abs(dl) / 0.6, 0, 1) * on)
    img *= (1 - 0.6 * seam)[..., None]
    img *= (1 + 0.12 * np.clip(1 - np.abs(np.abs(lat) - 41.2) / 0.6, 0, 1))[..., None]   # bevel highlight on one side
    for hemi in (1, -1):                                                             # fasteners
        for m0 in np.arange(-157.5, 180, 45):
            dl = ((lon - m0 + 180) % 360 - 180) * np.cos(np.radians(53)); dd = np.hypot(dl, lat - 53 * hemi)
            img *= (1 - 0.45 * np.clip(1 - np.abs(dd - 1.1) / 0.4, 0, 1) - 0.15 * (dd < 0.8))[..., None]
    img = mix(img, [40, 40, 42], np.clip((np.abs(lat) - 86) / 2, 0, 1))              # pole sockets (fuze / base)
    grime = blur(seam, 3) * 0.5 + np.clip((fb(rng, h, w, 50, 3) - 0.55) / 0.3, 0, 1) * 0.5
    img = mix(img, [62, 58, 52], grime * 0.45)
    img = scratches(img, rng, 120, (6, 40), np.array([215, 216, 220]), 0.45)
    img = scratches(img, rng, 60, (4, 20), np.array([70, 70, 72]), 0.35)
    for _ in range(3):                                                               # carbon scoring: soft soot smudges
        dx, dy = wdelta(h, w, rng.random() * w, rng.uniform(0.2, 0.8) * h)
        r = np.hypot(dx / rng.uniform(30, 60), dy / rng.uniform(15, 30)) * (1 + 0.5 * (pn(rng, h, w, 6) - 0.5))
        img *= (1 - 0.6 * np.clip(1 - r, 0, 1) ** 1.5)[..., None]
    img += rng.standard_normal((h, w, 1)) * 2
    return img


def thermal_band(rng, w=512, h=128):
    """Raised equator band: darker gunmetal with ribs across it (u = 8 tiles round the band), dark edge grooves."""
    y, x = np.mgrid[0:h, 0:w].astype(float)
    img = np.ones((h, w, 3)) * np.array([92, 94, 98], float)
    rib = 0.5 + 0.5 * np.cos(x / w * 2 * np.pi * 8)
    img *= (0.72 + 0.4 * rib ** 3)[..., None]
    img *= (1 - 0.55 * ((y < 10) | (y > h - 11)))[..., None]
    img *= (0.9 + 0.15 * pn(rng, h, w, 3, aniso=8))[..., None]
    img = scratches(img, rng, 30, (5, 25), np.array([190, 190, 194]), 0.4)
    img = mix(img, [62, 58, 52], np.clip((fb(rng, h, w, 30, 3) - 0.5) / 0.4, 0, 1) * 0.4)
    return img


def thermal_panel(rng, w=256, h=128):
    """Control panel face (RGBA: alpha = glow mask): dark plate with a bevelled border, an arming slider on the left,
    three small grey buttons, and a row of red indicator lights (the glowing ones in the alpha)."""
    y, x = np.mgrid[0:h, 0:w].astype(float)
    img = np.ones((h, w, 3)) * np.array([34, 34, 37], float)
    e = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y))
    img = mix(img, [120, 122, 126], (e < 6) * 1.0); img = mix(img, [18, 18, 20], (e >= 6) & (e < 9))
    glow = np.zeros((h, w))
    def rect(x0, y0, x1, y1):
        return (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    img = mix(img, [12, 12, 13], rect(20, 50, 110, 78) * 1.0)                         # slider track
    img = mix(img, [170, 172, 176], rect(28, 44, 50, 84) * 1.0)                       # slider knob
    img = mix(img, [90, 92, 96], rect(31, 47, 47, 81) * 1.0)
    for k in range(3):                                                               # buttons
        bx = 130 + k * 32
        img = mix(img, [16, 16, 18], rect(bx - 2, 70, bx + 22, 98) * 1.0)
        img = mix(img, [128, 130, 134], rect(bx, 72, bx + 20, 96) * 1.0)
    for k in range(4):                                                               # red indicator lights
        lx, ly = 136 + k * 26, 38
        d = np.hypot(x - lx, y - ly)
        on = k != 3                                                                   # last one dark
        img = mix(img, [14, 10, 10], d < 10)
        if on:
            img = mix(img, [255, 60, 40], np.clip((8 - d) / 2, 0, 1))
            img = mix(img, [255, 190, 170], np.clip((3.5 - d) / 1.5, 0, 1))
            glow = np.maximum(glow, np.clip((8.5 - d) / 2, 0, 1))
        else:
            img = mix(img, [70, 18, 14], np.clip((8 - d) / 2, 0, 1))
    img = scratches(img, rng, 25, (4, 18), np.array([150, 150, 154]), 0.35, wrap=False)
    img += rng.standard_normal((h, w, 1)) * 2
    return np.concatenate([img, glow[..., None] * 255], -1)


EMBLEM_SRC = ROOT / "textures/reference/emblem_coruscant_guard.png"


def coruscant_emblem(rng, w=512, h=512):
    """Coruscant Guard emblem printed in black on the armour, as an alpha-tested RGBA decal: alpha from the image's
    darkness (upscaled smoothly so the alpha-test edge is clean), colour near-black everywhere (mips don't lighten the
    edge), with paint chipped and scuffed away in places like the rest of the worn kit."""
    from PIL import ImageFilter
    g = Image.open(EMBLEM_SRC).convert("L")
    a = Image.fromarray(255 - np.asarray(g)).resize((w, h), Image.BICUBIC).filter(ImageFilter.GaussianBlur(1.2))
    a = np.clip((np.asarray(a, float) - 128) * 2.5 + 128, 0, 255)
    keep = 1 - np.clip((fb(rng, h, w, 6, 3) - 0.7) / 0.04, 0, 1) * np.clip((fb(rng, h, w, 60, 2) - 0.35) / 0.2, 0, 1)
    scr = wrapped_mask(h, w, lambda d, ox, oy: [d.line([tuple(p), tuple(p + q)], fill=255, width=2)
                                                for p, q in zip(rng.random((10, 2)) * [w, h], rng.normal(0, 30, (10, 2)))], wrap=False)
    a = a * keep * (1 - scr)
    col = np.ones((h, w, 3)) * np.array([26, 24, 24], float)
    col *= (0.85 + 0.3 * fb(rng, h, w, 40, 3))[..., None]
    col = mix(col, DUST, np.clip((fb(rng, h, w, 80, 3) - 0.55) / 0.4, 0, 1) * 0.25)
    return np.concatenate([col, a[..., None]], -1)


# ---------------------------------------------------------------- wrist computer screen (right forearm)
SCREEN_RGB = (70, 205, 255)                    # display colour; keep SCREEN_COLOR in signalshock_gear.lua (the light) in step
# red display for the black skin (gear skin 1, $texturegroup in build_gear.py); keep SCREEN_COLOR_RED in the lua in step
SCREEN_RGB_RED = (255, 40, 28)
SELFILLUM.update({"gear_wrist_screen", "gear_wrist_screen_red"})
SELFILLUM_TINT = {"gear_wrist_screen": 1.5, "gear_wrist_screen_red": 1.5}   # $selfillumtint: brighter than the texture
MONO = "C:/Windows/Fonts/consolab.ttf"


def wrist_screen(rng, w=512, h=256, rgb=SCREEN_RGB, warn=(255, 90, 60), bg=(4, 12, 18), grid=(8, 26, 36)):
    """Tactical HUD (RGBA, alpha = glow mask: the whole screen emits): radar with a sweep and contacts on the left,
    unit/vitals readouts, signal bars, a heartbeat trace along the bottom; scanlines, faint grid, edge falloff.
    Drawn at 2x and downsampled. u runs from the wrist end to the elbow end, v = 0 on the little-finger side."""
    from PIL import ImageDraw, ImageFilter, ImageFont
    k = 2; W, H = w * k, h * k
    col = tuple(rgb); dim = tuple(int(c * 0.35) for c in col); warn = tuple(warn)
    im = Image.new("RGB", (W, H), tuple(bg)); d = ImageDraw.Draw(im)
    for x in range(0, W, 32 * k // 2):                                               # faint grid
        d.line([(x, 0), (x, H)], fill=tuple(grid), width=1)
    for y in range(0, H, 32 * k // 2):
        d.line([(0, y), (W, y)], fill=tuple(grid), width=1)
    m = 10 * k                                                                       # frame + corner brackets
    d.rectangle([m, m, W - m, H - m], outline=dim, width=2 * k)
    for cx, cy, sx, sy in ((m, m, 1, 1), (W - m, m, -1, 1), (m, H - m, 1, -1), (W - m, H - m, -1, -1)):
        d.line([(cx, cy), (cx + sx * 26 * k, cy)], fill=col, width=3 * k)
        d.line([(cx, cy), (cx, cy + sy * 26 * k)], fill=col, width=3 * k)
    # radar
    rx, ry, rr = 92 * k, 112 * k, 72 * k
    sweep = Image.new("L", (W, H), 0); sd = ImageDraw.Draw(sweep)
    a0 = rng.uniform(0, 360)
    for i in range(60):                                                              # fading sweep wedge
        sd.pieslice([rx - rr, ry - rr, rx + rr, ry + rr], a0 - i - 1, a0 - i, fill=int(150 * (1 - i / 60) ** 2))
    im.paste(Image.new("RGB", (W, H), col), (0, 0), sweep)
    for f in (1.0, 0.66, 0.33):
        d.ellipse([rx - rr * f, ry - rr * f, rx + rr * f, ry + rr * f], outline=col if f == 1 else dim, width=2 * k)
    d.line([(rx - rr, ry), (rx + rr, ry)], fill=dim, width=k); d.line([(rx, ry - rr), (rx, ry + rr)], fill=dim, width=k)
    d.line([(rx, ry), (rx + rr * np.cos(np.radians(a0)), ry + rr * np.sin(np.radians(a0)))], fill=col, width=2 * k)
    for _ in range(3):                                                               # contacts
        a, r = rng.uniform(0, 2 * np.pi), rng.uniform(0.25, 0.85) * rr
        px, py = rx + r * np.cos(a), ry + r * np.sin(a)
        d.ellipse([px - 4 * k, py - 4 * k, px + 4 * k, py + 4 * k], fill=warn)
    d.polygon([(rx, ry - 7 * k), (rx - 5 * k, ry + 5 * k), (rx + 5 * k, ry + 5 * k)], fill=col)   # self
    # readouts
    big = ImageFont.truetype(MONO, 26 * k); small = ImageFont.truetype(MONO, 15 * k)
    x0 = 182 * k
    d.text((x0, 18 * k), "RASCAL", font=big, fill=col)
    d.text((x0 + 128 * k, 26 * k), "// G.A.R.", font=small, fill=dim)
    d.line([(x0, 54 * k), (W - 22 * k, 54 * k)], fill=dim, width=k)
    rows = [("HR", f"{rng.integers(68, 96):03d} BPM"), ("SUIT", f"{rng.integers(61, 89)}%"),
            ("AMMO", f"{rng.integers(20, 60):02d}/60"), ("COMM", "LINK OK")]
    for i, (a, b) in enumerate(rows):
        y = (64 + i * 24) * k
        d.text((x0, y), a, font=small, fill=dim); d.text((x0 + 58 * k, y), b, font=small, fill=col)
    bx, by = 400 * k, 152 * k                                                        # signal bars
    for i in range(6):
        bh = (8 + i * 8) * k
        d.rectangle([bx + i * 14 * k, by - bh, bx + i * 14 * k + 9 * k, by], fill=col if i < 4 else dim)
    d.text((400 * k, 68 * k), "SIG", font=small, fill=dim)
    # heartbeat trace
    y0, xs = 214 * k, np.arange(x0, W - 22 * k, 2)
    t = (xs - x0) / (60 * k)
    ph = t % 1.0
    ys = y0 - (np.exp(-((ph - 0.3) / 0.025) ** 2) * 26 - np.exp(-((ph - 0.36) / 0.02) ** 2) * 10
               + np.exp(-((ph - 0.55) / 0.06) ** 2) * 6) * k
    d.line(list(zip(xs.tolist(), ys.tolist())), fill=col, width=2 * k)
    d.line([(x0, y0 + 14 * k), (W - 22 * k, y0 + 14 * k)], fill=dim, width=k)
    glow = im.filter(ImageFilter.GaussianBlur(6 * k))                                # soft bloom round the lines
    img = np.maximum(np.asarray(im, float), np.asarray(glow, float) * 0.8)
    img = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((w, h), Image.LANCZOS), float)
    y, x = np.mgrid[0:h, 0:w].astype(float)
    img *= (0.88 + 0.12 * (y % 3 != 0))[..., None]                                   # scanlines
    e = np.minimum(np.minimum(x, w - 1 - x) / 40, np.minimum(y, h - 1 - y) / 30)
    img *= (0.75 + 0.25 * np.clip(e, 0, 1))[..., None]                               # dimmer toward the bezel
    img += rng.standard_normal((h, w, 1)) * 2
    return np.concatenate([img, np.full((h, w, 1), 255.0)], -1)


def cap_fabric(rng, w=512, h=512):
    """Black ripstop cotton/nylon (the patrol cap): near-black weave, faint ripstop grid, fading, a little lint."""
    y, x = np.mgrid[0:h, 0:w].astype(float)
    img = np.ones((h, w, 3)) * np.array([27, 27, 29], float)
    weave = 0.5 + 0.25 * np.sin(x * np.pi / 1.5) * np.sin(y * np.pi / 1.5)
    img *= (0.9 + 0.12 * weave)[..., None]
    grid = ((x % 32) < 1.6) | ((y % 32) < 1.6)
    img = mix(img, [38, 38, 41], grid * 0.5)
    img *= (0.88 + 0.22 * fb(rng, h, w, 80, 3))[..., None]                         # sun-fading / wear
    img = mix(img, [70, 68, 64], np.clip((fb(rng, h, w, 6, 2) - 0.78) / 0.2, 0, 1) * 0.35)   # lint / dust
    img += rng.standard_normal((h, w, 1)) * 2
    return img


def beret_felt(rng, w=512, h=512):
    """Black wool felt: no weave, fine fuzzy fibres, soft mottling (very matte)."""
    img = np.ones((h, w, 3)) * np.array([24, 24, 26], float)
    img *= (0.85 + 0.3 * fb(rng, h, w, 4, 3))[..., None]                          # fibre fuzz
    img *= (0.9 + 0.2 * fb(rng, h, w, 90, 3))[..., None]                          # mottling
    img = mix(img, [52, 50, 48], np.clip((fb(rng, h, w, 3, 2) - 0.8) / 0.2, 0, 1) * 0.3)   # lint
    img += rng.standard_normal((h, w, 1)) * 1.5
    return img


def beret_band(rng, w=256, h=64):
    """Black leather sweatband (u round the head, v across): smooth grain, a stitch row along each edge."""
    y, x = np.mgrid[0:h, 0:w].astype(float)
    img = np.ones((h, w, 3)) * np.array([17, 16, 16], float)
    img *= (0.9 + 0.2 * fb(rng, h, w, 6, 3))[..., None]
    for yy in (7, h - 8):
        st = (np.abs(y - yy) < 1.2) & ((x % 10) < 6)
        img = mix(img, [40, 38, 36], st * 0.9)
    img = mix(img, [55, 52, 48], np.clip((fb(rng, h, w, 20, 3) - 0.75) / 0.25, 0, 1) * 0.3)   # scuffs
    return img


FLASH_BLUE, FLASH_GOLD = np.array([36, 64, 158], float), np.array([228, 192, 46], float)


def beret_flash(rng, n=512):
    """Beret flash (RGBA, alpha-tested): shield with a flat top, straight sides and a round bottom, blue field, yellow
    bend from the top left to the bottom right (as worn), yellow merrowed border; satin-stitch embroidery shading."""
    y, x = np.mgrid[0:n, 0:n].astype(float)
    W = n * 0.84; x0 = (n - W) / 2; x1 = x0 + W; top = n * 0.02; bot = n * 0.98
    r = W / 2; cy = bot - r
    inside = (x >= x0) & (x <= x1) & (y >= top) & ((y <= cy) | (np.hypot(x - n / 2, y - cy) <= r))
    dist_side = np.minimum(np.minimum(x - x0, x1 - x), y - top)
    dist_bot = np.where(y > cy, r - np.hypot(x - n / 2, y - cy), np.inf)
    e = np.minimum(dist_side, dist_bot)                               # distance from the edge (inside)
    border = e < n * 0.045
    # bend: band between two parallel lines from the top-left toward the bottom-right
    u = ((x - x0) / W - (y - top) / (bot - top) * 0.72)
    bend = (u > 0.02) & (u < 0.27)
    img = np.where(bend[..., None], FLASH_GOLD, FLASH_BLUE)
    img = np.where(border[..., None], FLASH_GOLD * 0.97, img)
    # satin stitches: fine lines across each area (field diagonal one way, bend along its length, border across)
    st_field = 0.5 + 0.5 * np.sin((x + y) * 0.9)
    st_bend = 0.5 + 0.5 * np.sin((x * 0.75 - y * 0.55) * 1.4)
    ang = np.arctan2(y - cy, x - n / 2)
    st_border = 0.5 + 0.5 * np.sin(np.where(y > cy, ang * n * 0.35, (x + y) * 1.3))
    st = np.where(border, st_border, np.where(bend, st_bend, st_field))
    img = img * (0.82 + 0.26 * st)[..., None]
    img *= (1 - 0.35 * np.clip(1 - np.abs(e - n * 0.045) / 3, 0, 1))[..., None]   # groove inside the border
    img *= (0.88 + 0.12 * np.clip(e / (n * 0.02), 0, 1))[..., None]               # rolled edge
    img *= (0.93 + 0.1 * fb(rng, n, n, 40, 3))[..., None]
    img = mix(img, [90, 84, 70], np.clip((fb(rng, n, n, 30, 3) - 0.7) / 0.3, 0, 1) * 0.2)    # a little grime
    return np.concatenate([img, (inside * 255.0)[..., None]], -1)


PIN_SRC = ROOT / "textures/reference/pin_wings_of_the_eagle.png"


def beret_pin(rng, n=512):
    """Unit crest ("Wings of the Eagle", textures/reference/pin_wings_of_the_eagle.png) as an enamel pin (RGBA,
    alpha-tested): the white background flood-filled away from the borders, upscaled, a gold-tone metal edge round the
    silhouette (also replacing the photo's pale anti-aliased fringe), small scratches."""
    from PIL import ImageFilter
    src = Image.open(PIN_SRC).convert("RGB")
    s = n * 0.94 / max(src.size)
    src = src.resize((int(src.width * s), int(src.height * s)), Image.LANCZOS)
    a = np.asarray(src, float)
    white = a.min(-1) > 228
    bg = np.zeros(white.shape, bool)                                 # background = white reachable from the border
    from collections import deque
    hh, ww = white.shape
    dq = deque([(yy, xx) for yy in range(hh) for xx in (0, ww - 1)] + [(yy, xx) for xx in range(ww) for yy in (0, hh - 1)])
    while dq:
        yy, xx = dq.popleft()
        if 0 <= yy < hh and 0 <= xx < ww and white[yy, xx] and not bg[yy, xx]:
            bg[yy, xx] = True
            dq.extend(((yy + 1, xx), (yy - 1, xx), (yy, xx + 1), (yy, xx - 1)))
    img = np.zeros((n, n, 3)); al = np.zeros((n, n))
    oy, ox = (n - hh) // 2, (n - ww) // 2
    img[oy:oy + hh, ox:ox + ww] = a; al[oy:oy + hh, ox:ox + ww] = ~bg
    mi = Image.fromarray((al * 255).astype(np.uint8))
    m = np.asarray(mi.filter(ImageFilter.MaxFilter(3)), float) / 255           # gold-tone metal rim round the artwork
    rim = (m > 0.5) & (al < 0.5)
    near = np.asarray(Image.fromarray((~(al > 0.5) * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)), float) > 127
    fringe = near & (al > 0.5) & (img.min(-1) > 150)                          # pale anti-aliased edge of the photo
    gold = np.array([176, 142, 62], float)
    img = np.where((rim | fringe)[..., None], gold, img)
    img = np.where((img.min(-1) > 225)[..., None] & (al > 0.5)[..., None], np.array([222, 222, 226], float), img)  # white enamel -> silver
    img = scratches(img, rng, 20, (4, 16), np.array([235, 235, 240]), 0.25, wrap=False)
    return np.concatenate([img, (np.maximum(al, rim) * 255.0)[..., None]], -1)


PIN_GOLD = np.array([176, 142, 62], float)


def pin_normal(pin, rng, bevel=3.0, strength=5.0):
    """Normal map for the crest pin (RGBA; alpha = phong/envmap mask): the artwork's silhouette and the boundaries
    between enamel colours become small bevels, the metal rim is raised, so highlights from lights glint across the
    edges as the head moves. Mask: metal rim and silver brightest, coloured enamel softer."""
    from PIL import ImageFilter
    rgb, al = pin[..., :3], pin[..., 3] / 255
    gold = np.abs(rgb - PIN_GOLD).max(-1) < 30
    silver = rgb.min(-1) > 200
    lum = rgb.mean(-1) / 255
    hgt = al * 0.6 + gold * 0.5 + lum * 0.25                                        # raised rim, colour steps
    hb = np.asarray(Image.fromarray((np.clip(hgt, 0, 1.5) / 1.5 * 255).astype(np.uint8))
                    .filter(ImageFilter.GaussianBlur(bevel)), float) / 255
    hb += (fb(rng, *hb.shape, 3, 2) - 0.5) * 0.02                                   # fine surface texture
    dy, dx = np.gradient(hb)
    n = np.stack([-dx * strength, dy * strength, np.ones_like(hb)], -1)             # green = up (y flipped: image rows go down)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    mask = np.where(gold | silver, 1.0, 0.18 + 0.2 * lum) * (al > 0.5) + (1 - (al > 0.5)) * 0.0
    return np.concatenate([(n * 0.5 + 0.5) * 255, (mask * 255)[..., None]], -1)


# extra material parameters per texture (normal map name -> generated by NORMAL_MAPS)
NORMAL_MAPS = {"gear_pin": pin_normal}
VMT_EXTRA = {
    "gear_pin": {                                  # polished metal + enamel: tight warm highlights from lights, faint reflection
        "$bumpmap": "signalshock/gear/gear_pin_normal", "$phongexponent": "48", "$phongboost": "3",
        "$phongfresnelranges": "[0.6 0.85 1]", "$phongtint": "[1 0.92 0.75]",
        "$envmap": "env_cubemap", "$envmaptint": "[0.05 0.045 0.035]", "$normalmapalphaenvmapmask": "1",
    },
}


def weathered(tex, seed):
    """Worn variants of the textures the carrier and packs use, and weathered tapes/decal (only used there)."""
    out = {}
    for k, name in enumerate(WORN_FABRIC):
        out[name + "_worn"] = weather_fabric(np.tile(tex[name], (2, 2, 1)), np.random.default_rng(seed + 200 + k))
    out["gear_webbing_worn"] = weather_webbing(np.tile(tex["gear_webbing"], (1, 2, 1)), np.random.default_rng(seed + 210))
    out["gear_hardware_worn"] = weather_hardware(tex["gear_hardware"], np.random.default_rng(seed + 211))
    for k, name in enumerate(TAPES):
        out[name] = weather_tape(tex[name], np.random.default_rng(seed + 220 + k))
    out["gear_decal_republic"] = republic_decal(np.random.default_rng(seed + 230))           # worn, on the packs' IFAK
    out["gear_cap_emblem"] = republic_decal(np.random.default_rng(seed + 231), wear=False, rgb=CAP_EMBLEM_RED)  # clean, on the patrol cap
    out["gear_patch_airborne"] = patch_airborne(np.random.default_rng(seed + 240))
    out["gear_patch_twd"] = patch_twd(np.random.default_rng(seed + 280))                      # on both packs
    out["gear_decal_coruscant"] = coruscant_emblem(np.random.default_rng(seed + 241))
    out["gear_thermal"] = thermal(np.random.default_rng(seed + 250))
    out["gear_thermal_band"] = thermal_band(np.random.default_rng(seed + 251))
    out["gear_thermal_panel"] = thermal_panel(np.random.default_rng(seed + 252))
    out["gear_wrist_screen"] = wrist_screen(np.random.default_rng(seed + 260))
    # same HUD (same random layout) in red for the black skin; contacts in a pale amber so they still stand out
    out["gear_wrist_screen_red"] = wrist_screen(np.random.default_rng(seed + 260), rgb=SCREEN_RGB_RED, warn=(255, 210, 150),
                                                bg=(18, 4, 3), grid=(38, 9, 7))
    out["gear_cap_tape"] = cap_tape(np.random.default_rng(seed + 272))
    out["gear_red_paint"] = red_paint_tex(np.random.default_rng(seed + 290))               # kama thigh pouches
    out["gear_cap"] = cap_fabric(np.random.default_rng(seed + 270))
    out["gear_beret"] = beret_felt(np.random.default_rng(seed + 280))
    out["gear_beret_band"] = beret_band(np.random.default_rng(seed + 281))
    out["gear_flash"] = beret_flash(np.random.default_rng(seed + 282))
    out["gear_pin"] = beret_pin(np.random.default_rng(seed + 283))
    return out


VMT = """"VertexLitGeneric"
{{
	"$basetexture" "signalshock/gear/{name}"
	"$phong" "1"
	"$phongexponent" "{exp}"
	"$phongboost" "{boost}"
	"$phongfresnelranges" "[0.2 0.5 1]"
	"$halflambert" "1"
}}
"""


def build(seed=5, used=None):
    """Paint every gear texture to textures/gear/*.png. VMT/VTFs go to the addon only for the materials in `used`
    (the names the compiled model references; None = all), and stale ones for the rest are removed, so the addon
    ships no unused materials."""
    rng = np.random.default_rng(seed)
    OUT_PNG.mkdir(parents=True, exist_ok=True); OUT_MAT.mkdir(parents=True, exist_ok=True)
    c = camo(rng)
    tex = {"gear_camo": c, "gear_molle": molle(c, rng), "gear_webbing": webbing(rng), "gear_hardware": hardware(rng)}
    o = ocp(np.random.default_rng(seed + 100))       # own stream: adding OCP leaves the other textures unchanged
    tex["gear_black"] = black_fabric(np.random.default_rng(seed + 102))
    tex.update({"gear_ocp": o, "gear_ocp_molle": molle(o, np.random.default_rng(seed + 101), k=0.35)})
    if SCHEME == "black":
        # all-black kit: every camo surface becomes black nylon (a shade lighter than the webbing/hardware so the
        # seams, MOLLE rows and pouches still read); full-strength MOLLE shading, there's no camo for it to cut up
        b = nylon(np.random.default_rng(seed + 103))
        bm = molle(b, np.random.default_rng(seed + 104), k=1.0)
        tex.update({"gear_camo": b, "gear_molle": bm, "gear_ocp": b, "gear_ocp_molle": bm})
    tex["gear_grenade"] = grenade(np.random.default_rng(seed + 120))
    for k, (name, text) in enumerate(TAPES.items()):
        tex[name] = name_tape(text, np.random.default_rng(seed + 110 + k))
    tex.update(weathered(tex, seed))
    hdr = TEMPLATE_HDR.read_bytes()
    spec = {"gear_camo": (6, 0.15), "gear_molle": (6, 0.15), "gear_webbing": (8, 0.2), "gear_hardware": (20, 0.6),
            "gear_ocp": (6, 0.15), "gear_ocp_molle": (6, 0.15),
            "gear_black": (8, 0.2), "gear_grenade": (14, 0.45), "gear_decal_republic": (8, 0.15), "gear_tape_rascal": (8, 0.15), "gear_tape_gar": (8, 0.15)}
    spec.update({n + "_worn": (5, 0.1) for n in WORN_FABRIC})          # dusty, abraded: duller than new
    spec.update({"gear_webbing_worn": (6, 0.14), "gear_hardware_worn": (16, 0.5)})
    spec["gear_patch_airborne"] = (6, 0.1)
    spec["gear_patch_twd"] = (6, 0.1)
    spec["gear_decal_coruscant"] = (10, 0.25)                         # painted on the armour: a little sheen
    spec.update({"gear_thermal": (24, 1.2), "gear_thermal_band": (18, 0.8), "gear_thermal_panel": (12, 0.4)})   # metal
    spec["gear_wrist_screen"] = (40, 0.5)                             # glass
    spec["gear_wrist_screen_red"] = (40, 0.5)
    spec["gear_cap_tape"] = (5, 0.08)
    spec["gear_red_paint"] = (10, 0.3)                                # painted plastic, like the armour
    spec["gear_cap"] = (5, 0.08)                                      # matte fabric
    spec["gear_cap_emblem"] = (5, 0.1)
    spec.update({"gear_beret": (3, 0.04), "gear_beret_band": (22, 0.35), "gear_flash": (6, 0.12), "gear_pin": (30, 1.0)})
    for name, img in tex.items():
        a = np.clip(img, 0, 255).astype(np.uint8)
        Image.fromarray(a).save(OUT_PNG / f"{name}.png")
        if used is not None and name not in used:
            for f in (f"{name}.vmt", f"{name}.vtf", f"{name}_normal.vtf"):
                (OUT_MAT / f).unlink(missing_ok=True)
            continue
        e, bst = spec[name]
        vmt = VMT.format(name=name, exp=e, boost=bst)
        if name in SELFILLUM:                        # glow mask in the alpha
            write_vtf_rgba(OUT_MAT / f"{name}.vtf", a, hdr)
            vmt = vmt.replace('\t"$halflambert" "1"', '\t"$halflambert" "1"\n\t"$selfillum" "1"')
            if name in SELFILLUM_TINT:
                t = SELFILLUM_TINT[name]
                vmt = vmt.replace('\t"$selfillum" "1"', f'\t"$selfillum" "1"\n\t"$selfillumtint" "[{t} {t} {t}]"')
        elif a.shape[-1] == 4:                       # decal: alpha-tested, only the emblem is drawn
            write_vtf_rgba(OUT_MAT / f"{name}.vtf", a, hdr)
            vmt = vmt.replace('\t"$halflambert" "1"', '\t"$halflambert" "1"\n\t"$alphatest" "1"\n\t"$alphatestreference" "0.5"')
        else:
            write_vtf(OUT_MAT / f"{name}.vtf", a, hdr)
        if name in NORMAL_MAPS:
            nm = np.clip(NORMAL_MAPS[name](img, np.random.default_rng(seed + 300)), 0, 255).astype(np.uint8)
            Image.fromarray(nm).save(OUT_PNG / f"{name}_normal.png")
            write_vtf_rgba(OUT_MAT / f"{name}_normal.vtf", nm, hdr)
        for k, v in VMT_EXTRA.get(name, {}).items():                    # override or add parameters
            line = f'\t"{k}" "{v}"'
            if f'"{k}"' in vmt:
                vmt = "\n".join(line if l.strip().startswith(f'"{k}"') else l for l in vmt.split("\n"))
            else:
                vmt = vmt.replace('\t"$halflambert" "1"', '\t"$halflambert" "1"\n' + line)
        (OUT_MAT / f"{name}.vmt").write_text(vmt)
    print("textures:", ", ".join(tex))
    return tex


if __name__ == "__main__":
    build()
