"""Body armor: war-torn white with the shock-trooper red markings in the helmet's red paint.

Inputs : textures/original/armor.png      (stock 501st texture: shading, panel lines)
         textures/original/cg_armor.png   (same layout with the red shock markings -> where the red goes)
         textures/helmet.png              (the finished helmet: its red paint texels are the body's red palette)
Output : textures/armor.png

Layers: whitened base -> red markings (helmet red, mottled like the helmet paint, stock shading) ->
war-torn weathering (patchy crack network, chips, scorch marks, grime) over everything.
usage: python tools/paint_body.py [seed]
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
WHITE = np.array([222, 220, 214], np.float32)
MOTTLE_PX = 26                     # blotch size of the red paint's mottling (texels)

CRACK_CELL = (64, 30)              # crack network cell sizes (texels): main / fine
CRACK_COVER = (0.55, 0.35)         # fraction of the armor the cracks of each scale appear on
CRACK_W = 1.1
CRACK_STRENGTH = 0.0             # darkness of the crack lines (0.62 = the old war-torn cracks; 0 = none)
CHIP_DENSITY = 0.006
SCORCH_N = 9


def rng_for(seed):
    return np.random.default_rng(seed)


def value_noise(rng, shape, cell):
    """Smooth noise in [0, 1] with features ~cell texels (bicubic-upsampled random grid)."""
    gh, gw = shape[0] // cell + 3, shape[1] // cell + 3
    g = rng.random((gh, gw)).astype(np.float32)
    im = Image.fromarray(g, mode="F").resize((gw * cell, gh * cell), Image.BICUBIC)
    a = np.asarray(im)[cell:cell + shape[0], cell:cell + shape[1]]
    return np.clip(a, 0, 1)


def fbm(rng, shape, cell, octaves=4):
    out = np.zeros(shape, np.float32); amp, tot = 1.0, 0.0
    for o in range(octaves):
        c = max(2, cell >> o)
        out += amp * value_noise(rng, shape, c); tot += amp; amp *= 0.5
    out /= tot
    return (out - out.min()) / max(out.max() - out.min(), 1e-6)


def rank(a):
    """Map values to their quantile in [0, 1)."""
    flat = a.ravel()
    q = np.empty(flat.size, np.float32)
    q[np.argsort(flat, kind="stable")] = np.arange(flat.size, dtype=np.float32) / flat.size
    return q.reshape(a.shape)


def red_paint(rng, shape):
    """The helmet's red paint: mottle noise mapped by quantile through the red-paint texels of the finished
    helmet texture, so the body red has exactly the helmet's colours and their spread."""
    sys.path.insert(0, str(Path(__file__).parent))
    import mdlmesh, raster  # noqa: E401
    M = mdlmesh.load(ROOT / "addon/models/signalshock/signalshock.mdl")
    _, _, hmask = raster.bake_uv(M["helmet"], 1024)
    ht = np.asarray(Image.open(ROOT / "textures/helmet.png").convert("RGB")).astype(np.float32)
    r, g, b = ht[..., 0], ht[..., 1], ht[..., 2]
    px = ht[hmask & ((r - b) > 35) & (g / np.maximum(r, 1) < 0.5)]
    px = px[np.argsort(px @ np.array([0.3, 0.5, 0.2], np.float32))]
    px = px[int(0.03 * len(px)):int(0.94 * len(px))]     # drop the glints/AO extremes (read as glitter when tiled)
    m = 0.7 * fbm(rng, shape, MOTTLE_PX, 4) + 0.3 * fbm(rng, shape, max(3, MOTTLE_PX // 6), 2)
    idx = np.clip((rank(m) * (len(px) - 1)).astype(int), 0, len(px) - 1)
    print(f"red paint: {len(px)} helmet texels, mean {px.mean(0).round()}")
    return px[idx]


def worley_edges(rng, shape, cell, warp):
    """Distance to the nearest cell border of a jittered-grid Voronoi pattern, on warped coordinates."""
    H, W = shape
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    xx = xx + (fbm(rng, shape, cell, 3) - 0.5) * 2 * warp
    yy = yy + (fbm(rng, shape, cell, 3) - 0.5) * 2 * warp
    gh, gw = H // cell + 3, W // cell + 3
    pts = (rng.random((gh, gw, 2)).astype(np.float32) * 0.8 + 0.1) * cell
    cx, cy = np.floor(xx / cell).astype(int) + 1, np.floor(yy / cell).astype(int) + 1
    d1 = np.full(shape, np.inf, np.float32); d2 = d1.copy()
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            gx = np.clip(cx + ox, 0, gw - 1); gy = np.clip(cy + oy, 0, gh - 1)
            px = (gx - 1) * cell + pts[gy, gx, 0]; py = (gy - 1) * cell + pts[gy, gx, 1]
            d = np.hypot(xx - px, yy - py)
            closer = d < d1
            d2 = np.where(closer, d1, np.minimum(d2, d)); d1 = np.where(closer, d, d1)
    return (d2 - d1) * 0.5


def weathering(rng, shape):
    """Multiplicative darkening (cracks, chips, grime) and a scorch layer."""
    dark = np.ones(shape, np.float32)
    for cell, cover in zip(CRACK_CELL, CRACK_COVER):
        e = worley_edges(rng, shape, cell, warp=cell * 0.18)
        line = np.clip((CRACK_W - e) / 0.8 + 0.5, 0, 1)
        patch = fbm(rng, shape, cell * 5, 3)
        on = np.clip((patch - (1 - cover)) / 0.08, 0, 1)
        # break the lines up a little so they read as cracks, not a grid
        gaps = np.clip((fbm(rng, shape, max(4, cell // 3), 2) - 0.3) / 0.1, 0, 1)
        dark *= 1 - CRACK_STRENGTH * line * on * gaps
    # chips: small irregular flakes of paint knocked off to the dark undercoat
    n = fbm(rng, shape, 10, 3)
    thr = np.quantile(n, 1 - CHIP_DENSITY)
    chip = np.clip((n - thr) / 0.02, 0, 1)
    dark *= 1 - 0.8 * chip
    # scorch / blast marks: a few larger dark splotches with a soft sooty halo
    scorch = np.zeros(shape, np.float32)
    H, W = shape
    blob = fbm(rng, shape, 24, 4)
    for _ in range(SCORCH_N):
        cy, cx = rng.integers(0, H), rng.integers(0, W)
        r = rng.uniform(14, 34)
        yy, xx = np.ogrid[max(0, cy - 90):min(H, cy + 90), max(0, cx - 90):min(W, cx + 90)]
        d = np.hypot(yy - cy, xx - cx) / r
        sl = (slice(max(0, cy - 90), min(H, cy + 90)), slice(max(0, cx - 90), min(W, cx + 90)))
        core = np.clip((1.0 - d + (blob[sl] - 0.5) * 0.9) / 0.15, 0, 1)
        halo = np.clip(1.0 - d / 2.4, 0, 1) ** 2 * 0.45
        scorch[sl] = np.maximum(scorch[sl], np.maximum(core, halo))
    # grime: broad uneven dirt
    grime = 1 - 0.12 * fbm(rng, shape, 160, 4)
    return dark * grime, scorch


ISLAND_FILL = 0.5      # a UV island that is at least this red in the CG texture is painted red all over


def fill_red_islands(red_m):
    """The CG texture leaves parts of some red pieces unpainted (e.g. the inner flap of the shins, which the
    idle pose turns towards the camera). Paint every mostly-red UV island red all over."""
    sys.path.insert(0, str(Path(__file__).parent))
    import mdlmesh, raster, uv_islands  # noqa: E401
    a = mdlmesh.load(ROOT / "addon/models/signalshock/signalshock.mdl")["armor"]
    comp = uv_islands.islands(a)
    H, W = red_m.shape
    xy = (a["uv"] % 1) * np.array([W, H])
    attr = np.repeat((comp + 1).astype(np.float32)[:, None, None], 3, 1)
    img, _, zb = raster.rasterize(xy.astype(np.float64), np.zeros(a["uv"].shape[:2], np.float32), attr, W, H)
    ids = np.where(np.isfinite(zb), np.round(img[..., 0]).astype(int), 0)
    frac = np.bincount(ids.ravel(), weights=red_m.ravel(), minlength=comp.max() + 2) / np.maximum(np.bincount(ids.ravel(), minlength=comp.max() + 2), 1)
    full = np.isin(ids, np.nonzero(frac >= ISLAND_FILL)[0]) & (ids > 0)
    full = np.asarray(Image.fromarray((full * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)), np.float32) / 255
    added = np.clip(full - red_m, 0, 1)
    print(f"island fill: {int((frac[1:] >= ISLAND_FILL).sum())} islands, +{(added > 0.5).mean() * 100:.2f}% texels")
    return np.maximum(red_m, full), added


def waist_band_mask(shape):
    """Texels of the stock belt's band (kept in the mesh by reshape_helmet.py to fill the waist): the largest
    armor UV island lying in the waist slab."""
    sys.path.insert(0, str(Path(__file__).parent))
    import mdlmesh, raster, uv_islands, reshape_helmet as RH  # noqa: E401
    a = mdlmesh.load(ROOT / "_backup_model/signalshock.mdl")["armor"]
    comp = uv_islands.islands(a)
    best, bn = None, 0
    for k in range(comp.max() + 1):
        q = a["pos"][comp == k].reshape(-1, 3)
        if q[:, 2].min() >= RH.BELT_Z[0] and q[:, 2].max() <= RH.BELT_Z[1] and np.abs(q[:, 0]).max() <= RH.BELT_X:
            if (comp == k).sum() > bn:
                best, bn = k, (comp == k).sum()
    t = comp == best
    H, W = shape
    xy = (a["uv"][t] % 1) * np.array([W, H])
    _, m, _ = raster.rasterize(xy.astype(np.float64), np.zeros(xy.shape[:2], np.float32), np.ones(xy.shape[:2] + (1,), np.float32), W, H)
    m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)), np.float32) / 255
    print(f"waist band: {(m > 0.5).mean() * 100:.2f}% texels")
    return m


# ---------------------------------------------------------------- splatter pattern (textures/reference: blood-splatter
# shock trooper): white armour with red splats/drips/claw streaks all over, solid red boots, red rising up the shins
# (dense at the ankle), red cuffs at the wrists thinning up the forearms. Evaluated on each texel's 3D position (bind
# pose), so drips run down the model and shapes are continuous across UV seams.
# shoulder caps (where the arm patch and the Coruscant decal are) painted solid red on the white skin: shoulder_cap_mask
KNEE_STRIPE_W = 0.7                 # red stripe straight down the middle of each knee plate: width (units)
UNSTRIPED = ROOT / "textures/masks/armor_unstriped.png"   # the texture without the white-skin-only red (knee stripes,
                                                           # shoulder caps): make_dark_skin's source
PATTERN = "splatter"               # "splatter" (reference image) or "markings" (stock CG red markings)
BOOT_Z = 6.5                       # below: solid red boots
SHIN_Z = (5.0, 21.0)               # lower-leg red: ankle (dense) -> knee (none)
WRIST_T = (2.5, 10.0)              # forearm red: dense within 2.5 units of the wrist cuff, none 10 units up the arm
ARM_DIR = np.array([0.59, -0.81])  # (|x|, z) direction elbow -> wrist in the bind pose
BASE_DENSITY = 0.2                # splatter density on the rest of the armour (0..1)
SPLAT_N = 420
VEIN_COVER = 0.4                  # share of the armour carrying thin claw-like streaks


def noise3(p, cell, seed):
    """3D value noise in [0,1] at the points p (n,3), features ~cell units."""
    r = np.random.default_rng(seed); perm = r.permutation(256); val = r.random(256).astype(np.float32)
    g = p / cell; i = np.floor(g).astype(np.int64); f = (g - i).astype(np.float32); f = f * f * (3 - 2 * f)
    out = np.zeros(len(p), np.float32)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out += w * val[perm[(perm[(perm[(i[:, 0] + dx) & 255] + i[:, 1] + dy) & 255] + i[:, 2] + dz) & 255]]
    return out


def fbm3(p, cell, octaves, seed):
    out = np.zeros(len(p), np.float32); a, t = 1.0, 0.0
    for o in range(octaves):
        out += a * noise3(p, cell / 2 ** o, seed + 17 * o); t += a; a *= 0.5
    out /= t
    return (out - out.min()) / max(out.max() - out.min(), 1e-6)


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def density(P, hand):
    """Red density 0..1: high at the ankles and wrists, BASE_DENSITY elsewhere. Returns (D, leg, arm)."""
    z = P[:, 2]
    leg = smooth(SHIN_Z[1] - z, 0, SHIN_Z[1] - SHIN_Z[0]) ** 1.2 * (np.abs(P[:, 0]) < 12)
    q = np.stack([np.abs(P[:, 0]), z], 1)
    t = -((q - hand) @ ARM_DIR)                                  # distance up the arm from the wrist cuff
    arm = smooth(WRIST_T[1] - t, 0, WRIST_T[1] - WRIST_T[0]) * (np.abs(P[:, 0]) > 13) * (z > 30)
    return BASE_DENSITY + (1 - BASE_DENSITY) * np.maximum(leg, arm), leg, arm


class Grid:
    """Texel positions bucketed in 3D cells, for gathering the texels near a splat."""
    def __init__(self, P, cell=3.0):
        self.cell = cell
        k = np.floor(P / cell).astype(np.int64)
        self.key = (k[:, 0] + 512) * 1048576 + (k[:, 1] + 512) * 1024 + (k[:, 2] + 512)
        self.order = np.argsort(self.key, kind="stable"); self.sk = self.key[self.order]

    def near(self, c, rad):
        n = int(np.ceil(rad / self.cell)); k0 = np.floor(c / self.cell).astype(np.int64)
        out = []
        for dx in range(-n, n + 1):
            for dy in range(-n, n + 1):
                for dz in range(-n, n + 1):
                    kk = (k0[0] + dx + 512) * 1048576 + (k0[1] + dy + 512) * 1024 + (k0[2] + dz + 512)
                    a, b = np.searchsorted(self.sk, kk), np.searchsorted(self.sk, kk, "right")
                    if b > a:
                        out.append(self.order[a:b])
        return np.concatenate(out) if out else np.zeros(0, int)


def splat(P, N, c, n, rng, R0, aa):
    """One blood splat at c (surface normal n), radius R0: ragged core, tapering spikes with tip droplets, drips
    running down the surface, satellite droplets. Returns coverage 0..1 for the points P (normals N)."""
    up = np.array([0, 0, 1.0]); t1 = up - n * (n @ up)
    vert = np.linalg.norm(t1)                                     # 1 on vertical surfaces, 0 on horizontal
    t1 = t1 / vert if vert > 0.15 else np.cross(n, [1.0, 0, 0]) / max(np.linalg.norm(np.cross(n, [1.0, 0, 0])), 1e-6)
    t2 = np.cross(n, t1)
    d = P - c
    a, b, h = d @ t2, d @ t1, d @ n
    ok = ((N @ n) > 0.15) & (np.abs(h) < 2.5)
    r = np.hypot(a, b); th = np.arctan2(b, a)
    ph = rng.random(3) * 6.283
    edge = 1 + 0.25 * np.sin(3 * th + ph[0]) + 0.15 * np.sin(5 * th + ph[1]) + 0.1 * np.sin(9 * th + ph[2])
    m = np.clip((R0 * edge - r) / aa + 0.5, 0, 1)
    for _ in range(rng.integers(4, 13)):                          # spikes
        ang = rng.random() * 6.283; L = R0 * rng.uniform(1.4, 4.5); w0 = R0 * rng.uniform(0.15, 0.4)
        along = r * np.cos(th - ang); perp = np.abs(r * np.sin(th - ang))
        wid = w0 * np.clip(1 - along / L, 0, 1) ** 0.8
        m = np.maximum(m, np.clip((wid - perp) / aa + 0.5, 0, 1) * (along > 0) * (along < L) * (wid > 0.01))
        if rng.random() < 0.6:                                    # droplet thrown off the tip
            tip = (L + R0 * rng.uniform(0.2, 0.8)) * np.array([np.cos(ang), np.sin(ang)])
            m = np.maximum(m, np.clip((w0 * rng.uniform(0.4, 0.9) - np.hypot(a - tip[0], b - tip[1])) / aa + 0.5, 0, 1))
    for _ in range(rng.poisson(0.4 + 2.2 * vert)):                # drips (gravity: down the surface)
        x = rng.uniform(-0.7, 0.7) * R0; Ld = R0 * rng.uniform(1.0, 3.0) + rng.uniform(0.5, 4.5) * vert
        wd = R0 * rng.uniform(0.14, 0.28) + 0.05
        u = np.clip(-b / Ld, 0, 1)
        wob = 0.08 * np.sin(-b * rng.uniform(1.5, 3.0) + rng.random() * 6)
        dr = np.clip((wd * (1 - 0.45 * u) - np.abs(a - x - wob)) / aa + 0.5, 0, 1) * (b < 0) * (b > -Ld)
        bulb = np.clip((wd * 1.35 - np.hypot(a - x, b + Ld)) / aa + 0.5, 0, 1)
        m = np.maximum(m, np.maximum(dr, bulb))
    for _ in range(rng.integers(4, 22)):                          # satellites
        rr = R0 * rng.uniform(1.3, 4.5); ang = rng.random() * 6.283; rad = R0 * rng.uniform(0.05, 0.2) + 0.03
        m = np.maximum(m, np.clip((rad - np.hypot(a - rr * np.cos(ang), b - rr * np.sin(ang))) / aa + 0.5, 0, 1))
    return m * ok


def splatter_mask(rng, pos, nrm, mask, aa=0.05):
    """Red coverage (H, W) of the splatter pattern from the baked texel positions/normals, and its solid part
    (boots, ankle/wrist ends)."""
    H, W = mask.shape
    idx = np.flatnonzero(mask); P = pos.reshape(-1, 3)[idx].astype(np.float64); N = nrm.reshape(-1, 3)[idx]
    a = mdl_armor()["pos"].reshape(-1, 3)
    hand = np.array([np.abs(a[:, 0]).max(), a[np.argmax(np.abs(a[:, 0])), 2]])
    D, leg, arm = density(P, hand)
    seed = int(rng.integers(1 << 30))
    # solid red: boots, and the ankle/wrist ends where the density is highest, with a ragged noisy edge
    F = D + 0.42 * (fbm3(P, 2.5, 4, seed) - 0.5) + 0.25 * (fbm3(P * [1, 1, 0.25], 1.2, 3, seed + 5) - 0.5)
    solid = smooth(F, 0.74, 0.78) * (np.maximum(leg, arm) > 0)
    solid = np.maximum(solid, smooth(BOOT_Z - P[:, 2], -0.1, 0.1) * (np.abs(P[:, 0]) < 12))
    # vertical drip streaks (noise stretched along z), more where the density is higher
    st = fbm3(P * [1, 1, 0.12], 0.9, 3, seed + 9)
    streak = smooth(st, 0.86 - 0.3 * D, 0.89 - 0.3 * D) * smooth(fbm3(P, 6, 2, seed + 11), 0.45, 0.6)
    # thin branching claw streaks (ridges of a 3D noise), in patches
    rid = 1 - np.abs(2 * fbm3(P, 3.2, 3, seed + 13) - 1)
    gate = smooth(fbm3(P, 9, 2, seed + 15), 1 - VEIN_COVER * (0.7 + D), 1.05 - VEIN_COVER * (0.7 + D))
    vein = smooth(rid, 0.935, 0.96) * gate
    red = np.maximum.reduce([solid, streak * 0.95, vein * 0.95])
    # splats, placed with probability ~ density
    G = Grid(P)
    pick = rng.choice(len(P), SPLAT_N, p=(D ** 1.6) / (D ** 1.6).sum())
    for i in pick:
        R0 = float(np.clip(rng.lognormal(np.log(0.55), 0.5), 0.15, 1.8))
        near = G.near(P[i], R0 * 6.5 + 5)
        if len(near):
            red[near] = np.maximum(red[near], splat(P[near], N[near], P[i], N[i], rng, R0, aa))
    out = np.zeros(H * W, np.float32); out[idx] = red
    sol = np.zeros(H * W, np.float32); sol[idx] = solid
    print(f"splatter: {SPLAT_N} splats, red on {(red > 0.5).mean() * 100:.1f}% of armour texels")
    return out.reshape(H, W), sol.reshape(H, W)


def knee_stripe_mask(shape):
    """Coverage (0..1) of a vertical stripe down the middle of each knee plate: on the knee plates' front UV islands
    (centred at knee height, |x| 2.5..5, reaching furthest forward), texels within KNEE_STRIPE_W / 2 in x of the plate's
    middle (model space, so it runs straight up the leg)."""
    sys.path.insert(0, str(Path(__file__).parent))
    import raster, uv_islands  # noqa: E401
    a = mdl_armor()
    comp = uv_islands.islands(a)
    out = np.zeros(shape, np.float32)
    n = 0
    for k in range(comp.max() + 1):
        sel = comp == k
        q = a["pos"][sel].reshape(-1, 3)
        c = q.mean(0)
        if not (20 < c[2] < 25 and 2.5 < abs(c[0]) < 5 and q[:, 1].min() < -3.7 and sel.sum() >= 50):
            continue
        pos, _, mk = raster.bake_uv({key: v[sel] for key, v in a.items() if key in ("pos", "uv", "nrm")}, shape[0])
        xc = (q[:, 0].min() + q[:, 0].max()) / 2
        out = np.maximum(out, mk * np.clip((KNEE_STRIPE_W / 2 - np.abs(pos[..., 0] - xc)) / 0.06 + 0.5, 0, 1))
        n += 1
    print(f"knee stripes: {n} plates")
    return out


def shoulder_cap_mask(shape):
    """The two shoulder caps (the rounded plates the arm patch / Coruscant decal sit on): whole UV islands, solid red."""
    sys.path.insert(0, str(Path(__file__).parent))
    import raster, uv_islands  # noqa: E401
    a = mdl_armor()
    comp = uv_islands.islands(a)
    sel = np.zeros(len(comp), bool)
    for k in range(comp.max() + 1):
        q = a["pos"][comp == k].reshape(-1, 3); c = q.mean(0)
        if 56 < c[2] < 62 and 8 < abs(c[0]) < 12 and (comp == k).sum() >= 300:
            sel |= comp == k
    _, _, mk = raster.bake_uv({key: v[sel] for key, v in a.items() if key in ("pos", "uv", "nrm")}, shape[0])
    print(f"shoulder caps: {sel.sum()} triangles")
    return mk.astype(np.float32)


def mdl_armor():
    sys.path.insert(0, str(Path(__file__).parent))
    import mdlmesh  # noqa: E401
    # the original mesh (_backup_model, before reshape_helmet.py): the stock belt is collapsed in the body, but the ARC
    # model draws it with this texture, so its texels are painted at their real positions
    return mdlmesh.load(ROOT / "_backup_model/signalshock.mdl")["armor"]


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 11
    rng = rng_for(seed)
    src = np.asarray(Image.open(ROOT / "textures/original/armor.png").convert("RGB")).astype(np.float32)
    cg = np.asarray(Image.open(ROOT / "textures/original/cg_armor.png").convert("RGB")).astype(np.float32)
    shape = src.shape[:2]

    # ---- base: 501st blue -> white (as whiten_armor.py)
    r, g, b = src[..., 0], src[..., 1], src[..., 2]
    blue = np.clip((b - np.maximum(r, g) - 3) / 14, 0, 1)[..., None]
    lum = src @ np.array([0.3, 0.5, 0.2], np.float32)
    blue_lum = np.median(lum[blue[..., 0] > 0.9])
    white_lum = np.median(lum[(blue[..., 0] == 0) & (lum > 150)])
    detail = np.clip(lum / blue_lum, 0.2, 1.6)[..., None]
    base = src * (1 - blue) + WHITE * (white_lum / WHITE.mean()) * np.clip(0.75 + 0.25 * detail, 0.55, 1.12) * blue

    # stock shading (panel lines, AO) of the armor plates, 1.0 = flat white plate
    # waist band (was the belt): plain white plate, keeping only a soft hint of its moulded segments
    import reshape_helmet as RH  # noqa: E401
    band = waist_band_mask(shape)[..., None] if RH.REMOVE_BELT else np.zeros(shape + (1,), np.float32)
    plain = WHITE * (white_lum / WHITE.mean())
    if band.any():
        seg = np.clip(0.9 + 0.1 * lum / max(np.median(lum[band[..., 0] > 0.5]), 1), 0.82, 1.02)[..., None]
        base = base * (1 - band) + plain * seg * band
    blum = base @ np.array([0.3, 0.5, 0.2], np.float32)
    shade = np.clip(blum / white_lum, 0.2, 1.1)[..., None]

    if PATTERN == "splatter":
        # ---- red splatter pattern (reference image), on the armour plates (not the dark undersuit/greebles)
        sys.path.insert(0, str(Path(__file__).parent))
        import raster  # noqa: E401
        pos, nrm, mask = raster.bake_uv(mdl_armor(), shape[0])
        red_m, solid = splatter_mask(rng_for(seed + 1000), pos, nrm, mask)
        on_plate = np.clip((blum - 60) / 40, 0, 1)
        # splatter only on the plates; solid red covers the whole boot/shin/cuff pieces, including the parts the
        # stock texture shades dark (inner shin flaps, boot sides), without inheriting that darkness
        added = solid * (1 - on_plate)
        red_m = np.maximum(red_m * on_plate, solid)
    else:
        # ---- red shock markings where the CG texture has red
        cr, cgc, cb = cg[..., 0], cg[..., 1], cg[..., 2]
        red_m = np.clip((cr - np.maximum(cgc, cb) - 18) / 22, 0, 1)
        red_m, added = fill_red_islands(red_m)
        red_m = red_m * (1 - band[..., 0]); added = added * (1 - band[..., 0])
    stripe = np.maximum(knee_stripe_mask(shape), shoulder_cap_mask(shape))   # white skin only: knee stripes, red caps
    paint = red_paint(rng, shape)                 # same draws, same order as before the stripes: identical texture
    dark, scorch = weathering(rng, shape)
    finish = lambda red_m: finish_armor(paint, shade, base, blum, band, added, red_m, dark, scorch)
    out = finish(red_m)
    UNSTRIPED.parent.mkdir(exist_ok=True)
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(UNSTRIPED)
    out = finish(np.maximum(red_m, stripe))
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(ROOT / "textures/armor.png")
    print("wrote textures/armor.png (+ unstriped copy for the black skin)")


def finish_armor(paint, shade, base, blum, band, added, red_m, dark, scorch):
    """Red paint over the white base where red_m, then the war-torn weathering (dark, scorch)."""
    red_m = np.asarray(Image.fromarray((red_m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7)), np.float32)[..., None] / 255
    # keep the helmet's brightness on average: shading only modulates around the red areas' median
    shade_n = shade / np.median(shade[red_m[..., 0] > 0.5])
    # where the island fill added red over the stock texture's dark parts, don't inherit their darkness
    shade_n = np.where(added[..., None] > 0, np.clip(shade_n, 0.8, 1.1), shade_n)
    paint = paint * np.clip(shade_n, 0.3, 1.15)
    out = base * (1 - red_m) + paint * red_m
    print(f"red markings: {(red_m[..., 0] > 0.5).mean() * 100:.1f}% of texels")

    # ---- war-torn weathering on the armor plates (white and red); dark suit/greebles mostly untouched
    plate = np.clip((blum - 70) / 50, 0, 1)[..., None]
    plate = np.maximum(np.maximum(plate, red_m), band)
    out = out * (1 - plate * (1 - dark[..., None]))
    soot = np.array([28, 25, 23], np.float32)
    s = (scorch * plate[..., 0])[..., None]
    out = out * (1 - s) + soot * shade * s
    return out


if __name__ == "__main__":
    main()
