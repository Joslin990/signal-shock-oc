"""Tiling textures for the tactical gear: multicam-style camo, OCP-layout camo in red/black (plate carrier, drop pouches), camo with MOLLE webbing rows,
black nylon webbing, black cordura (pack shoulder straps), black hardware. Writes textures/gear/*.png, addon/materials/signalshock/gear/*.vtf + .vmt."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
from vtflib import write_vtf  # noqa: E402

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


def molle(camo_img, rng):
    """1" webbing rows with 1" gaps (tile = 6 units -> 3 rows), bar-tacked every 1.5 units (4 columns)."""
    img = camo_img.copy()
    y = np.arange(S); x = np.arange(S)
    per = S / 3
    yy = (y % per) / per                       # 0..1 within a row period
    band = ((yy > 0.08) & (yy < 0.5)).astype(float)
    band_soft = np.clip(np.minimum(yy - 0.08, 0.5 - yy) / 0.02, 0, 1) * band
    web = camo_img * 0.92 + np.array([6, 4, 2])
    img = img * (1 - band_soft[:, None, None]) + web * band_soft[:, None, None]
    # shadow under each row, highlight on its top edge
    sh = np.exp(-((yy - 0.53) / 0.025) ** 2) * 0.35
    hi = np.exp(-((yy - 0.09) / 0.015) ** 2) * 0.12
    img *= (1 - sh + hi)[:, None, None]
    # bar tacks (stitch columns) across the rows
    colp = S / 4
    xx = (x % colp) / colp
    tack = (np.abs(xx - 0.5) < 0.012).astype(float)
    img *= 1 - 0.35 * (tack[None, :] * band[:, None])[..., None]
    # seam lines along the row edges
    seam = (np.abs(yy - 0.11) < 0.004) | (np.abs(yy - 0.47) < 0.004)
    img *= 1 - 0.18 * seam[:, None, None]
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


def hardware(rng):
    img = np.ones((S, S, 3)) * np.array([38, 37, 35], float)
    img *= (0.85 + 0.3 * fbm(rng, S, 40, 3))[..., None]
    img += rng.standard_normal((S, S, 1)) * 2
    return img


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


def build(seed=5):
    rng = np.random.default_rng(seed)
    OUT_PNG.mkdir(parents=True, exist_ok=True); OUT_MAT.mkdir(parents=True, exist_ok=True)
    c = camo(rng)
    tex = {"gear_camo": c, "gear_molle": molle(c, rng), "gear_webbing": webbing(rng), "gear_hardware": hardware(rng)}
    o = ocp(np.random.default_rng(seed + 100))       # own stream: adding OCP leaves the other textures unchanged
    tex["gear_black"] = black_fabric(np.random.default_rng(seed + 102))
    tex.update({"gear_ocp": o, "gear_ocp_molle": molle(o, np.random.default_rng(seed + 101))})
    hdr = TEMPLATE_HDR.read_bytes()
    spec = {"gear_camo": (6, 0.15), "gear_molle": (6, 0.15), "gear_webbing": (8, 0.2), "gear_hardware": (20, 0.6),
            "gear_ocp": (6, 0.15), "gear_ocp_molle": (6, 0.15),
            "gear_black": (8, 0.2)}
    for name, img in tex.items():
        a = np.clip(img, 0, 255).astype(np.uint8)
        Image.fromarray(a).save(OUT_PNG / f"{name}.png")
        write_vtf(OUT_MAT / f"{name}.vtf", a, hdr)
        e, bst = spec[name]
        (OUT_MAT / f"{name}.vmt").write_text(VMT.format(name=name, exp=e, boost=bst))
    print("textures:", ", ".join(tex))
    return tex


if __name__ == "__main__":
    build()
