"""Paints the ARC equipment (models/signalshock/signalshock_arc.mdl, see setup_arc.py) to match the Signal Shock armour.

After the reference screenshot of the red ARC trooper (Dec 2026):
- grey ARC plates (chest plate, gauntlets, shin guards, pistol pouches, wearer's right pauldron) -> the body's white
- the 501st blue (gauntlet/shin stripes, wearer's left pauldron, kama trim) -> the helmet's red paint
  (kama trim a darker red)
- chest plate: red double-line design running down to the belt and the red Galactic Republic cog
  (textures/reference/emblem_republic_cog.jpg) on the upper chest, a little toward the wearer's left (the ammo pauldron hangs on the right)
- blood splatter like the body (paint_body.splatter_mask, evaluated on the texels' 3D positions) on the white and red
  plates; on red paint it shows as darker, dried blood. Then the body's weathering (chips, scorches, grime).
- unchanged: ammo pauldron, ARC backpack, pauldron collar ring, black details, the gauntlet's indicator lights.

Inputs : Jajoff's ARC textures in _source_501st/ (exported once to textures/original/arc/)
Output : textures/arc/{armor_arc,pauldron,cama,gunpouches}.png -> python tools/build_textures.py
usage  : python tools/paint_arc.py [seed]
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).parent))
import mdlmesh  # noqa: E402
import paint_body as PB  # noqa: E402
import raster  # noqa: E402
import uv_islands  # noqa: E402
import vtflib  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "_source_501st/materials/jajoff/sps"
ARC_MDL = ROOT / "addon/models/signalshock/signalshock_arc.mdl"
OUT = ROOT / "textures/arc"
ORIG = ROOT / "textures/original/arc"

# texture -> (source VTF, output size, mesh material)
TEXTURES = {
    "armor_arc": (SRC / "cgi501/trooper/armor_arc.vtf", 2048),
    "pauldron": (SRC / "cgi501/trooper/pauldron.vtf", 2048),
    "gunpouches": (SRC / "cgishared/gunpouches.vtf", 1024),
    "cama": (SRC / "cgi501/trooper/cama.vtf", 1024),
}
MIRRORED = {"gunpouches"}     # left and right pieces share UV space: splatter in mirrored (|x|) space so both agree
SPLATTER = {"armor_arc": 1.0, "pauldron": 1.0, "gunpouches": 0.45}   # splat density relative to the body's
KAMA_TRIM = 0.72              # kama trim: red paint darkened by this
DRIED = 0.5                   # blood on red paint: the paint darkened by this
LIGHTS_UV = (0.88, 0.0, 1.0, 0.22)   # armor_arc: the gauntlet's indicator lights (u0, v0, u1, v1), left as is

# chest design, in the chest plate's front view: X = x / half width (+ = wearer's left), T = 0 bottom .. 1 top
LINE_W = 0.15                 # stroke width (model units)
LINE_GAP = 0.13               # gap between the two strokes of a double line
LINES = [  # (points, double?)
    ([(0.99, 0.96), (0.58, 0.70), (0.58, 0.50), (0.14, 0.20), (0.14, -0.2)], True),
    ([(0.99, 0.56), (0.64, 0.30), (0.64, -0.2)], True),
]
WEDGES = [[(0.30, -0.1), (0.44, -0.1), (0.44, 0.24), (0.30, 0.10)]]   # solid red slanted blocks above the belt
EMBLEM = (0.36, 0.64, 0.27)   # cog centre X, T and radius (in X units): beside the ammo pauldron, as in the reference
CHEST_SPECKS = 0.006          # chest plate: fine blood specks only (share of texels), the design stays readable
FRONT_NY = (-0.25, -0.45)     # the design fades in on texels facing forward (normal y from .. to)


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def source(name):
    path, size = TEXTURES[name]
    ORIG.mkdir(parents=True, exist_ok=True)
    rgb, hdr = vtflib.read_vtf_any(path)
    rgb = np.asarray(rgb)[..., :3]
    Image.fromarray(rgb).save(ORIG / f"{name}.png")
    (ORIG / f"{name}.hdr").write_bytes(hdr)
    if rgb.shape[0] != size:
        rgb = np.asarray(Image.fromarray(rgb).resize((size, size), Image.LANCZOS))
    return rgb.astype(np.float32)


def body_white():
    """The finished body armour's white paint (median of its clean white texels)."""
    a = np.asarray(Image.open(ROOT / "textures/armor.png").convert("RGB")).astype(np.float32)
    lum = a @ np.array([0.3, 0.5, 0.2], np.float32)
    sat = a.max(-1) - a.min(-1)
    return np.median(a[(sat < 18) & (lum > 150)], 0)


def tri_area(mesh):
    p = mesh["pos"]
    return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum()


def island_mask(mesh, keep, size):
    """Texels of the UV islands for which keep(positions) is true."""
    comp = uv_islands.islands(mesh)
    sel = np.zeros(len(comp), bool)
    for k in range(comp.max() + 1):
        if keep(mesh["pos"][comp == k].reshape(-1, 3)):
            sel |= comp == k
    xy = (mesh["uv"][sel] % 1) * size
    _, m, _ = raster.rasterize(xy.astype(np.float64), np.zeros(xy.shape[:2], np.float32),
                               np.ones(xy.shape[:2] + (1,), np.float32), size, size)
    return np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))) > 127


def seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def in_poly(P, poly):
    x, y = P[:, 0], P[:, 1]
    inside = np.zeros(len(P), bool)
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        c = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / np.where(y1 != y0, y1 - y0, 1e-9) + x0)
        inside ^= c
    return inside


REPUBLIC_SRC = ROOT / "textures/reference/emblem_republic_cog.jpg"


def republic_cog(P, c, R):
    """Galactic Republic emblem (textures/reference/emblem_republic_cog.jpg, as on the IFAK decal): coverage 0..1 from
    the image's redness, its outer ring scaled to radius R around c (front view, image up = +z)."""
    n = 1024
    src = np.asarray(Image.open(REPUBLIC_SRC).convert("RGB").resize((n, n), Image.BICUBIC), np.float32)
    red = src[..., 0] - (src[..., 1] + src[..., 2]) / 2
    a = np.asarray(Image.fromarray(np.clip(red * 2, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5)), np.float32)
    a = np.clip((a - 100) / 60 + 0.5, 0, 1)
    ys, xs = np.nonzero(a > 0.5)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    rad = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2
    u = cx + (P[:, 0] - c[0]) / R * rad                    # image x: right = +x (wearer's left, viewer's right)
    v = cy - (P[:, 1] - c[1]) / R * rad                    # image y: down = -z
    ok = (u >= 0) & (u <= n - 1) & (v >= 0) & (v <= n - 1)
    u0, v0 = np.clip(np.floor(u).astype(int), 0, n - 2), np.clip(np.floor(v).astype(int), 0, n - 2)
    fu, fv = np.clip(u - u0, 0, 1), np.clip(v - v0, 0, 1)
    val = (a[v0, u0] * (1 - fu) * (1 - fv) + a[v0, u0 + 1] * fu * (1 - fv)
           + a[v0 + 1, u0] * (1 - fu) * fv + a[v0 + 1, u0 + 1] * fu * fv)
    return np.where(ok, val, 0).astype(np.float32)


def chest_design(pos, nrm, chest):
    """Red line design + cog on the chest plate: coverage (H, W) from the texels' front-projected positions."""
    idx = np.flatnonzero(chest)
    P3 = pos.reshape(-1, 3)[idx]
    front = P3[nrm.reshape(-1, 3)[idx][:, 1] < -0.2]
    XW = np.percentile(np.abs(front[:, 0]), 99.5)
    Z0, Z1 = np.percentile(front[:, 2], 0.5), np.percentile(front[:, 2], 99.5)
    print(f"chest plate front: half width {XW:.2f}, z {Z0:.2f}..{Z1:.2f}")
    to_m = lambda X, T: np.array([X * XW, Z0 + T * (Z1 - Z0)])
    P = P3[:, [0, 2]].astype(np.float64)
    aa = 0.03
    cov = np.zeros(len(P), np.float32)
    for pts, double in LINES:
        for s in (1, -1):                                   # mirrored on both sides
            d = np.full(len(P), np.inf)
            mp = [to_m(s * X, T) for X, T in pts]
            for a, b in zip(mp, mp[1:]):
                d = np.minimum(d, seg_dist(P, a, b))
            if double:
                o = LINE_GAP / 2
                c = np.clip((d - o) / aa + 0.5, 0, 1) * np.clip((o + LINE_W - d) / aa + 0.5, 0, 1)
            else:
                c = np.clip((LINE_W / 2 - d) / aa + 0.5, 0, 1)
            cov = np.maximum(cov, c)
    for poly in WEDGES:
        for s in (1, -1):
            cov = np.maximum(cov, in_poly(P, [tuple(to_m(s * X, T)) for X, T in poly]).astype(np.float32))
    ex, et, er = EMBLEM
    c = to_m(ex, et)
    em = republic_cog(P, c, er * XW)
    # the emblem sits on clean white: no lines under it
    clear = np.hypot(*(P - c).T) < er * XW * 1.12
    cov = np.where(clear, em, cov)
    ny = nrm.reshape(-1, 3)[idx][:, 1]
    cov *= smooth(-ny, -FRONT_NY[0], -FRONT_NY[1])
    out = np.zeros(chest.size, np.float32); out[idx] = cov
    return out.reshape(chest.shape)


def paint(name, mesh, rng, white, redp, design=None, whiten=None, protect=None, splatter=True, trim=None):
    src = source(name)
    S = src.shape[0]
    r, g, b = src[..., 0], src[..., 1], src[..., 2]
    lum = src @ np.array([0.3, 0.5, 0.2], np.float32)
    sat = src.max(-1) - src.min(-1)
    blue = np.clip((b - np.maximum(r, g) - 3) / 14, 0, 1)
    grey = smooth(lum, 38, 58) * np.clip((28 - sat) / 10, 0, 1) * (1 - blue)
    if whiten is not None:                                  # chest plate: all of it white (it is darker than the other
        # plates in the stock texture), its blue dashes too; only the black details stay
        grey = np.where(whiten, np.maximum(grey, smooth(lum, 20, 32)), grey); blue = blue * ~whiten
    if protect is not None:
        blue, grey = blue * ~protect, grey * ~protect
    plate_lum = np.median(lum[grey > 0.9]) if (grey > 0.9).any() else 1
    if whiten is not None:                                  # shade each region relative to its own paint
        plate_lum = np.where(whiten, np.median(lum[whiten & (grey > 0.9)]), plate_lum)
    blue_lum = np.median(lum[blue > 0.9]) if (blue > 0.9).any() else 1
    detail = np.clip(lum / plate_lum, 0.2, 1.6)[..., None]
    wcol = white * np.clip(0.75 + 0.25 * detail, 0.55, 1.12)
    bshade = np.clip(lum / blue_lum, 0.55, 1.25)[..., None]
    rcol = redp * bshade * (trim or 1.0)
    G, B = grey[..., None], blue[..., None]
    out = src * (1 - G - B).clip(0, 1) + wcol * G + rcol * B
    redbase = B
    if design is not None:                                  # chest design: red paint over the white plate
        D = (design * grey)[..., None]
        out = out * (1 - D) + redp * np.clip(detail, 0.75, 1.1) * D
        redbase = np.maximum(redbase, D)
    print(f"{name}: plate lum {np.median(plate_lum):.0f}, blue lum {blue_lum:.0f}, white {(grey > 0.5).mean() * 100:.0f}%, "
          f"red {(redbase[..., 0] > 0.5).mean() * 100:.0f}%")
    plate = np.maximum(G, B)
    if splatter:
        pos, nrm, mask = raster.bake_uv(mesh, S, outer_center=[0, 0, 40])
        if name in MIRRORED:
            pos[..., 0] = np.abs(pos[..., 0]); nrm[..., 0] = np.abs(nrm[..., 0])
        body = PB.mdl_armor()
        n0 = PB.SPLAT_N
        PB.SPLAT_N = max(8, int(n0 * SPLATTER[name] * tri_area(mesh) / tri_area(body)))
        m, _ = PB.splatter_mask(PB.rng_for(int(rng.integers(1 << 30))), pos, nrm, mask)
        PB.SPLAT_N = n0
        m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7)), np.float32) / 255
        if protect is not None:
            m = m * ~protect
        if whiten is not None:                              # chest plate: fine specks instead of big splats
            n = np.asarray(Image.fromarray(((rng.random((S, S)) * 255)).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.3)), np.float32)
            thr = np.quantile(n, 1 - CHEST_SPECKS)
            specks = smooth(n, thr - 1.0, thr + 1.0)
            m = np.where(whiten, specks, m)
        M = (m[..., None] * plate)
        olum = out @ np.array([0.3, 0.5, 0.2], np.float32)
        shade = np.clip(olum / max(np.median(olum[grey > 0.9]) if (grey > 0.9).any() else 1, 1), 0.3, 1.15)[..., None]
        if whiten is not None:
            shade = np.where(whiten[..., None], 1.0, shade)
        blood = redp * shade * (1 - redbase * (1 - DRIED))     # on red paint: darker, dried blood
        out = out * (1 - M) + blood * M
    dark, scorch = PB.weathering(rng, (S, S))
    out = out * (1 - plate * (1 - dark[..., None]))
    s = (scorch * plate[..., 0])[..., None] * 0.8
    out = out * (1 - s) + np.array([28, 25, 23], np.float32) * s
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(OUT / f"{name}.png")
    print("wrote", OUT / f"{name}.png")


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    rng = np.random.default_rng(seed)
    white = body_white()
    print("body white", white.round())
    A = mdlmesh.load(ARC_MDL)

    # armor_arc: chest plate (front, z > 50), gauntlets, shin guards
    S = TEXTURES["armor_arc"][1]
    chest = island_mask(A["armor_arc"], lambda q: q[:, 2].min() > 50 and q[:, 1].mean() < 0 and np.abs(q[:, 0]).max() < 12, S)
    pos, nrm, mask = raster.bake_uv(A["armor_arc"], S, outer_center=[0, 0, 40])
    design = chest_design(pos, nrm, chest & mask)
    yy, xx = np.mgrid[0:S, 0:S] / S
    u0, v0, u1, v1 = LIGHTS_UV
    lights = (xx >= u0) & (xx <= u1) & (yy >= v0) & (yy <= v1)
    redp = PB.red_paint(rng, (S, S))
    paint("armor_arc", A["armor_arc"], rng, white, redp, design=design, whiten=chest, protect=lights)

    S = TEXTURES["pauldron"][1]
    paint("pauldron", A["pauldron"], rng, white, PB.red_paint(rng, (S, S)))
    S = TEXTURES["gunpouches"][1]
    paint("gunpouches", A["gunpouches"], rng, white, PB.red_paint(rng, (S, S)))
    S = TEXTURES["cama"][1]
    paint("cama", A["cama"], rng, white, PB.red_paint(rng, (S, S)), splatter=False, trim=KAMA_TRIM)


if __name__ == "__main__":
    main()
