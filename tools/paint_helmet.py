"""Paints the Signal Shock helmet design onto textures/original/helmet.png -> textures/helmet.png

Design is drawn in (azimuth, elevation) degrees on the wrap-around canvas (see canvas.py),
then baked into the helmet's UV layout using the model's geometry.
"""
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).parent))
import canvas as C  # noqa: E402
import mdlmesh  # noqa: E402
import raster  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SS = 3  # canvas supersampling
CW, CH = C.W * SS, C.H * SS

RED = np.array([108, 19, 17], np.float32)       # shock trooper red (dark crimson)
RED_DARK = np.array([48, 8, 8], np.float32)      # outline red
CRACK = np.array([196, 150, 140], np.float32)    # chipped paint in cracks
WHITE = np.array([222, 220, 214], np.float32)
GRIME = np.array([150, 112, 78], np.float32)     # tan/brown weathering

# label values
NONE, R, W, K = 0, 1, 2, 3


def P(az, el):
    return C.px(az, el, SS)


def poly(d, pts, lab, mirror=False):
    d.polygon([P(a, e) for a, e in pts], fill=lab)
    if mirror:
        d.polygon([P(-a, e) for a, e in pts], fill=lab)


def bezier(pts, n=60):
    pts = np.array(pts, float)
    out = []
    for t in np.linspace(0, 1, n):
        q = pts.copy()
        while len(q) > 1:
            q = q[:-1] * (1 - t) + q[1:] * t
        out.append(q[0])
    return np.array(out)


def thorn_branch(d, ctrl, w0, w1, lab, rng, thorn_every=6, thorn_len=(3.5, 7.0), mirror=True):
    """Tapered curved branch with sharp thorns, in degree space."""
    for sgn in ((1, -1) if mirror else (1,)):
        c = [(a * sgn, e) for a, e in ctrl]
        path = bezier(c)
        tang = np.gradient(path, axis=0)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
        nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)
        widths = np.linspace(w0, w1, len(path))
        left = path + nrm * widths[:, None] / 2
        right = path - nrm * widths[:, None] / 2
        pts = list(map(tuple, left)) + list(map(tuple, right[::-1])) + [tuple(path[-1] + tang[-1] * 2.5)]
        poly(d, pts, lab)
        side = 1
        for i in range(thorn_every, len(path) - 4, thorn_every):
            side = -side if rng.random() < 0.8 else side
            L = rng.uniform(*thorn_len) * (1 - 0.5 * i / len(path))
            base_w = widths[i] * 0.9 + 0.8
            b = path[i] + nrm[i] * side * widths[i] * 0.4
            tip = b + (nrm[i] * side * 0.75 + tang[i] * 0.65) * L
            poly(d, [tuple(b - tang[i] * base_w), tuple(b + tang[i] * base_w * 0.6), tuple(tip)], lab)


def fang(d, top_az, top_el, length, width, lab, down=True, curve=0.0):
    s = -1 if down else 1
    tip = (top_az + curve, top_el + s * length)
    pts = [(top_az - width / 2, top_el),
           (top_az - width * 0.42 + curve * 0.3, top_el + s * length * 0.45),
           tip,
           (top_az + width * 0.42 + curve * 0.3, top_el + s * length * 0.45),
           (top_az + width / 2, top_el)]
    poly(d, pts, lab)


def crack_lines(d, region_center, spread, rng, n=9, lab=K):
    for _ in range(n):
        a = region_center[0] + rng.uniform(-spread[0], spread[0])
        e = region_center[1] + rng.uniform(-spread[1], spread[1])
        ang = rng.uniform(0, 2 * math.pi)
        pts = [(a, e)]
        for _ in range(rng.randint(4, 9)):
            ang += rng.uniform(-0.8, 0.8)
            step = rng.uniform(1.5, 3.5)
            a += math.cos(ang) * step; e += math.sin(ang) * step
            pts.append((a, e))
            if rng.random() < 0.25:  # small fork
                fa = ang + rng.choice([-1, 1]) * rng.uniform(0.6, 1.2)
                d.line([P(a, e), P(a + math.cos(fa) * 3, e + math.sin(fa) * 3)], fill=lab, width=max(1, SS))
        d.line([P(*p) for p in pts], fill=lab, width=max(2, int(1.4 * SS)), joint="curve")


def draw_design():
    rng = random.Random(7)
    im = Image.new("L", (CW, CH), NONE)
    d = ImageDraw.Draw(im)

    # ---------- dome: thorn branches (behind the skull)
    thorn_branch(d, [(48, 24), (62, 40), (80, 55), (108, 70)], 3.8, 0.7, R, rng)
    thorn_branch(d, [(56, 22), (80, 30), (100, 40), (128, 46)], 3.2, 0.6, R, rng)
    thorn_branch(d, [(34, 54), (42, 66), (52, 78), (72, 87)], 2.6, 0.5, R, rng, thorn_every=7)
    thorn_branch(d, [(150, 30), (160, 48), (172, 60), (180, 72)], 2.6, 0.5, R, rng)
    thorn_branch(d, [(118, 12), (128, 26), (140, 30), (152, 34)], 2.2, 0.5, R, rng, thorn_every=8)

    # ---------- skull
    d.ellipse([P(-38, 86), P(38, 30)], fill=R)                       # cranium (red)
    face = [(-30, 52), (-35, 44), (-32, 35), (-22, 30), (-18, 25), (18, 25), (22, 30),
            (32, 35), (35, 44), (30, 52), (16, 56), (0, 57), (-16, 56)]
    poly(d, [(a * 1.1, 41 + (e - 41) * 1.12) for a, e in face], R)   # red outline around the skull
    poly(d, face, W)                                                  # skull face (white)
    poly(d, [(-28, 48), (-7, 45), (-5, 38), (-11, 33.5), (-22, 34), (-29, 40)], R, mirror=True)  # eyes
    poly(d, [(0, 38.5), (-4.8, 31.5), (-2.6, 29.2), (0, 31), (2.6, 29.2), (4.8, 31.5)], R)        # nose
    d.line([P(-19, 25.2), P(19, 25.2)], fill=R, width=int(1.2 * SS))                             # teeth base
    for a in (-15, -11, -7, -2.5, 2.5, 7, 11, 15):                                                # tooth gaps
        d.line([P(a, 25), P(a * 1.05, 30.5)], fill=R, width=int(1.1 * SS))
    d.line([P(-17, 28.0), P(17, 28.0)], fill=R, width=max(1, int(0.6 * SS)))
    crack_lines(d, (0, 70), (28, 12), rng, n=16)                      # cracked cranium

    # ---------- visor surround + T stem
    poly(d, [(-59, 26.5), (59, 26.5), (59, 1), (14, 0), (6, -16), (-6, -16), (-14, 0), (-59, 1)], R)
    # jagged thorns off the lower visor edge into the cheek plates
    for a, L in ((-50, 7), (-40, 10), (-30, 6), (-22, 9)):
        poly(d, [(a - 2.5, 1.5), (a + 2.5, 1.5), (a + 1.2, 1.5 - L)], R, mirror=True)
    # spikes up off the top edge (around the skull teeth)
    for a, L in ((-52, 6), (-44, 9), (-36, 5), (-27, 7)):
        poly(d, [(a - 2.2, 26), (a + 2.2, 26), (a - 1.5, 26 + L)], R, mirror=True)

    # ---------- cheek plate borders (outer edge red, jagged)
    poly(d, [(-60, 6), (-50, 6), (-48, -4), (-52, -8), (-47, -14), (-50, -21), (-62, -24), (-64, 0)], R, mirror=True)

    # ---------- lower face / jaw: red with white fangs
    jaw = [(-58, -18), (-44, -21), (-30, -17), (-16, -13.5), (0, -12), (16, -13.5), (30, -17), (44, -21), (58, -18),
           (64, -30), (60, -52), (-60, -52), (-64, -30)]
    poly(d, jaw, R)
    # upper fangs hanging from the mouth grille line
    for a, L, w in ((-38, 9, 4.5), (-31, 16, 5.5), (-24, 8, 4), (-17, 13, 5), (-9, 7, 4), (-3, 11, 4.5)):
        top = -12.5 - 7.5 * (abs(a) / 40) ** 2
        fang(d, a, top, L, w, W, down=True, curve=0.8 if a < 0 else -0.8)
        fang(d, -a, top, L, w, W, down=True, curve=-0.8 if a < 0 else 0.8)
    # lower fangs rising from the chin
    for a, L, w in ((-44, 9, 5), (-36, 13, 5.5), (-28, 7, 4), (-10, 6, 3.5)):
        fang(d, a, -50, L, w, W, down=False)
        fang(d, -a, -50, L, w, W, down=False)

    # ---------- torn red band around the bottom rim + side tears
    pts = [(-180, -52)]
    a = -180.0
    while a < 180:
        pts.append((a, -40 + rng.uniform(-4, 3)))
        a += rng.uniform(2.5, 5)
        if rng.random() < 0.35:
            pts.append((a, -40 + rng.uniform(6, 13)))  # spike up
            a += rng.uniform(1.5, 3)
    pts += [(180, -40), (180, -52)]
    poly(d, pts, R)
    for sgn in (1, -1):
        for base_a, L in ((95, 24), (104, 15), (124, 20), (142, 12), (165, 18)):
            a0 = sgn * base_a
            poly(d, [(a0 - 3.5, -38), (a0 + 3.5, -38), (a0 + sgn * 3, -38 + L)], R)
    return im


def noise(h, w, scales, rng):
    """Value noise that tiles horizontally (the canvas wraps around the head at az +-180)."""
    acc = np.zeros((h, w), np.float32)
    tot = 0
    for s, amp in scales:
        gw = max(2, w // s)
        g = rng.random((max(2, h // s), gw)).astype(np.float32)
        pad = 3
        gp = np.concatenate([g[:, -pad:], g, g[:, :pad]], 1)
        cell = w / gw
        big_w = int(round(cell * (gw + 2 * pad)))
        big = np.asarray(Image.fromarray(gp).resize((big_w, h), Image.BICUBIC))
        x0 = int(round(cell * pad))
        acc += amp * big[:, x0:x0 + w]
        tot += amp
    return acc / tot


def main():
    src = np.asarray(Image.open(ROOT / "textures/original/helmet.png").convert("RGB")).astype(np.float32)
    S = src.shape[0]
    M = mdlmesh.load(ROOT / "addon/models/signalshock/signalshock.mdl")
    pos, nrm, mask = raster.bake_uv(M["helmet"], S)

    # --- 1. remove 501st blue -> white (keep the texture's detail)
    r, g, b = src[..., 0], src[..., 1], src[..., 2]
    blue = np.clip((b - np.maximum(r, g) - 3) / 14, 0, 1)[..., None]
    lum = src @ np.array([0.3, 0.5, 0.2], np.float32)
    blue_lum = np.median(lum[blue[..., 0] > 0.9]) if (blue > 0.9).any() else 60
    white_lum = np.median(lum[(blue[..., 0] == 0) & (lum > 150)])
    detail = np.clip(lum / blue_lum, 0.2, 1.6)[..., None]
    # keep the blue area's scratches/grain but at white-panel brightness
    whitened = WHITE * (white_lum / WHITE.mean()) * np.clip(0.75 + 0.25 * detail, 0.55, 1.12)
    base = src * (1 - blue) + whitened * blue
    lum = base @ np.array([0.3, 0.5, 0.2], np.float32)
    shade = np.clip(lum / white_lum, 0.25, 1.15)[..., None]

    # --- 2. design canvas -> per-texel labels
    lab = np.asarray(draw_design())
    nrng = np.random.default_rng(3)
    def soft(m, r=1.2):
        return np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r * SS))).astype(np.float32) / 255
    red = (lab == R) | (lab == K)
    crack = lab == K
    # outline band: red pixels near non-red
    near_nonred = np.asarray(Image.fromarray((~red * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * int(0.7 * SS) + 1))) > 0
    outline = red & near_nonred
    chips = noise(CH, CW, [(6, 1.0), (14, 0.6), (40, 0.4)], nrng)
    grime_n = noise(CH, CW, [(10, 0.5), (30, 1.0), (90, 1.0)], nrng)
    chan = np.stack([soft(red, 0.5), soft(outline, 0.4), soft(crack, 0.4), chips, grime_n], -1)

    xy = C.xy(pos, SS)
    xi = np.clip(xy[..., 0], 0, CW - 1).astype(int)
    yi = np.clip(xy[..., 1], 0, CH - 1).astype(int)
    t = chan[yi, xi]  # (S,S,5)
    m_red, m_out, m_crack, n_chip, n_grime = [t[..., k:k + 1] for k in range(5)]
    _, el = C.az_el(pos)

    # --- 3. weathering: tan grime, heavier toward the bottom
    gw = np.clip((15 - el) / 45, 0, 1)[..., None] * 0.7 + 0.2
    g_amt = np.clip((n_grime - 0.45) * 3.0, 0, 1) * gw
    out = base * (1 - g_amt) + (GRIME * shade) * g_amt

    # --- 4. red paint (+ dark outline, chipped edges, cracks)
    edge_chip = np.clip((n_chip - (0.78 - 0.25 * m_out)) * 6, 0, 1)
    paint = m_red * (1 - edge_chip * 0.85)
    red_col = RED * shade * (0.9 + 0.2 * n_grime)
    red_col = red_col * (1 - m_out) + RED_DARK * shade * m_out
    red_col = red_col * (1 - m_crack) + CRACK * shade * m_crack
    out = out * (1 - paint) + red_col * paint

    final = np.where(mask[..., None], out, src)
    Image.fromarray(np.clip(final, 0, 255).astype(np.uint8)).save(ROOT / "textures/helmet.png")
    Image.fromarray((lab * 80).astype(np.uint8)).resize((C.W, C.H)).save(ROOT / "textures/original/helmet_design_preview.png")
    print("wrote textures/helmet.png")


if __name__ == "__main__":
    main()


# ======================================================================
# Back-of-helmet fill in the reference's style (used by compose_helmet.py)
# ======================================================================
REF_RED = np.array([86, 28, 17], np.float32)
REF_RED_DARK = np.array([38, 16, 9], np.float32)
REF_BROWN = np.array([122, 86, 56], np.float32)


def draw_back():
    rng = random.Random(11)
    im = Image.new("L", (CW, CH), NONE)
    d = ImageDraw.Draw(im)
    # thorn branches sweeping back over the dome (continuing the ones on the front/sides)
    thorn_branch(d, [(95, 35), (115, 50), (135, 62), (160, 72)], 3.6, 0.6, R, rng, thorn_every=5, thorn_len=(4, 8))
    thorn_branch(d, [(110, 20), (128, 30), (148, 38), (172, 44)], 3.2, 0.6, R, rng, thorn_every=5, thorn_len=(4, 7))
    thorn_branch(d, [(140, 55), (155, 68), (168, 78), (180, 84)], 2.8, 0.5, R, rng, thorn_every=6)
    thorn_branch(d, [(150, 12), (160, 24), (170, 30), (180, 34)], 2.6, 0.5, R, rng, thorn_every=6)
    # (the dome top stays white like the reference; the skull/cranium come from the projection.
    #  the crack call is kept on a scratch canvas only so the rng sequence below is unchanged)
    crack_lines(ImageDraw.Draw(Image.new("L", (CW, CH))), (0, 74), (36, 12), rng, n=22)
    # torn red band around the bottom rim with flame-like tongues
    pts = [(-180, -52)]
    a = -180.0
    while a < 180:
        pts.append((a, -42 + rng.uniform(-3, 3)))
        a += rng.uniform(2.5, 5)
        if rng.random() < 0.4:
            pts.append((a, -42 + rng.uniform(7, 16)))
            a += rng.uniform(1.5, 3)
    pts += [(180, -42), (180, -52)]
    poly(d, pts, R)
    # continue both thorn sets down the back of the head to the rim
    thorn_branch(d, [(150, 14), (143, 0), (137, -18), (133, -40)], 2.6, 0.5, R, rng, thorn_every=6)
    thorn_branch(d, [(111, 22), (109, 6), (111, -14), (115, -40)], 3.0, 0.5, R, rng, thorn_every=6)
    return im


def stock_shade(stock):
    """Per-texel shading (panel lines, AO) of the stock texture, 1.0 = white panel."""
    r, g, b = stock[..., 0], stock[..., 1], stock[..., 2]
    blue = np.clip((b - np.maximum(r, g) - 3) / 14, 0, 1)[..., None]
    lum = stock @ np.array([0.3, 0.5, 0.2], np.float32)
    white_lum = np.median(lum[(blue[..., 0] == 0) & (lum > 150)])
    shade = np.clip(lum / white_lum, 0.25, 1.15)[..., None]
    blue_lum = np.median(lum[blue[..., 0] > 0.9])
    return shade * (1 - blue) + np.clip(0.75 + 0.25 * lum[..., None] / blue_lum, 0.55, 1.1) * blue


def back_fill(stock, pos, mask):
    """White upper / brown-with-white-chips lower, red thorns + torn rim. Returns float RGB (S,S,3)."""
    r, g, b = stock[..., 0], stock[..., 1], stock[..., 2]
    blue = np.clip((b - np.maximum(r, g) - 3) / 14, 0, 1)[..., None]
    lum = stock @ np.array([0.3, 0.5, 0.2], np.float32)
    white_lum = np.median(lum[(blue[..., 0] == 0) & (lum > 150)])
    shade = np.clip(lum / white_lum, 0.25, 1.15)[..., None]
    blue_lum = np.median(lum[blue[..., 0] > 0.9])
    shade = shade * (1 - blue) + np.clip(0.75 + 0.25 * lum[..., None] / blue_lum, 0.55, 1.1) * blue
    white = WHITE * shade

    lab = np.asarray(draw_back())
    red = lab == R
    near = np.asarray(Image.fromarray((~red * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * int(0.7 * SS) + 1))) > 0
    outline = red & near
    nrng = np.random.default_rng(5)
    chips = noise(CH, CW, [(5, 1.0), (12, 0.8), (30, 0.5)], nrng)
    big = noise(CH, CW, [(25, 1.0), (60, 1.0)], nrng)

    def soft(m, rad=0.5):
        return np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(rad * SS))).astype(np.float32) / 255
    halo = np.asarray(Image.fromarray((red * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * int(1.6 * SS) + 1))) > 0
    chan = np.stack([soft(red), soft(outline, 0.4), chips, big, soft(halo, 0.6)], -1)
    xy = C.xy(pos, SS)
    xi = np.clip(xy[..., 0], 0, CW - 1).astype(int); yi = np.clip(xy[..., 1], 0, CH - 1).astype(int)
    t = chan[yi, xi]
    m_red, m_out, n_chip, n_big, m_halo = [t[..., k:k + 1] for k in range(5)]
    _, el = C.az_el(pos)
    el = el[..., None]

    # lower half: brown base showing through torn white paint (like the reference's sides)
    lower = np.clip((12 + (n_big - 0.5) * 30 - el) / 8, 0, 1)
    worn = np.clip((n_big + n_chip * 0.18 - 0.5) * 9, 0, 1) * lower
    worn = worn * (1 - m_halo)  # clean white margin around the thorns so they read over the camo
    out = white * (1 - worn) + REF_RED * shade * (0.9 + 0.2 * n_chip) * worn
    # dark rim on torn edges of the white paint
    edge = np.clip(1 - np.abs(worn - 0.5) * 4, 0, 1) * lower
    out = out * (1 - 0.35 * edge)
    # red paint
    red_col = REF_RED * shade * (0.85 + 0.3 * n_chip)
    red_col = red_col * (1 - m_out) + REF_RED_DARK * shade * m_out
    chip = np.clip((n_chip - 0.8) * 6, 0, 1)
    pr = m_red * (1 - 0.8 * chip)
    out = out * (1 - pr) + red_col * pr
    return out

