"""Final helmet texture = reference projection (direct + mirrored) over a style-matched fill.

Inputs : textures/reference/proj_*.png   (from project_ref.py)
         textures/original/helmet.png    (stock, for panel-line detail in the fill)
Output : textures/helmet.png
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).parent))
import canvas as C  # noqa: E402
import mdlmesh  # noqa: E402
import paint_helmet as PH  # noqa: E402
import project_aligned as PA  # noqa: E402
import raster  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REFD = ROOT / "textures/reference"
TARGET_WHITE = 212.0


def load(name, gray=False):
    im = Image.open(REFD / name)
    return np.asarray(im.convert("L" if gray else "RGB")).astype(np.float32)


def tone(ref_img):
    """Gain so the reference's white paint lands at TARGET_WHITE; soft roll-off for highlights."""
    lum = ref_img @ np.array([0.3, 0.5, 0.2], np.float32)
    sat = ref_img.max(-1) - ref_img.min(-1)
    white = lum[(sat < 22) & (lum > 70)]
    g = TARGET_WHITE / np.percentile(white, 60)
    return g


def softclip(x, knee=225.0):
    over = np.maximum(x - knee, 0)
    return np.minimum(x, knee) + (255 - knee) * (1 - np.exp(-over / (255 - knee)))


def clean_projection(proj, shade, dome=None, keep_dark=None):
    """The reference photo has studio reflections baked into its white paint (chrome look) and brown
    camo on the sides. Flatten white/grey paint to clean white over the stock shading, and turn the
    brown into the design's red. Red paint and the dark visor/grille stay as projected."""
    r, g, b = proj[..., 0], proj[..., 1], proj[..., 2]
    lum = proj @ np.array([0.3, 0.5, 0.2], np.float32)
    warm = r - b                                    # ~0 for white/grey/blue-ish reflections
    # white / grey / blue-tinted paint (not red, not brown, not the near-black visor)
    w_white = (np.clip((30 - warm) / 15, 0, 1) * np.clip((lum - 55) / 25, 0, 1))[..., None]
    if keep_dark is not None:
        # on the skull only real white paint gets flattened; the cranium's dark worn/cracked tones stay
        w_white = w_white * np.where(keep_dark, np.clip((lum - 120) / 30, 0, 1)[..., None], 1)
    # brown camo: warm, with green well above a red paint's
    gr = g / np.maximum(r, 1)
    w_brown = (np.clip((gr - 0.48) / 0.1, 0, 1) * np.clip((warm - 25) / 15, 0, 1) * np.clip((lum - 40) / 20, 0, 1))[..., None]
    if dome is not None:
        # the reference's dome has no brown camo: warm tones there are shaded/weathered white paint
        w_white = np.where(dome, np.maximum(w_white, w_brown * np.clip((lum - 70) / 30, 0, 1)[..., None]), w_white)
        w_brown = np.where(dome, 0, w_brown)
        if keep_dark is not None:
            # off the skull, anything on the dome that isn't red paint is white paint in the photo's
            # shadow (grey-beige patches beside the skull): flatten it fully
            w_off = (np.clip((gr - 0.5) / 0.1, 0, 1) * np.clip((lum - 50) / 20, 0, 1))[..., None]
            w_white = np.where(dome & ~keep_dark, np.maximum(w_white, w_off), w_white)

    # keep a little of the photo's paint wear, but none of its reflections
    detail = np.clip(lum / np.maximum(np.asarray(Image.fromarray(lum.astype(np.uint8)).filter(ImageFilter.GaussianBlur(6)), np.float32), 1), 0.85, 1.1)[..., None]
    white = PH.WHITE * shade * (0.96 * detail)
    out = proj * (1 - w_white) + white * w_white
    brown_lum = 95.0
    red = PH.REF_RED * shade * np.clip(lum[..., None] / brown_lum, 0.8, 1.15)
    out = out * (1 - w_brown) + red * w_brown
    return out


DOME_EL = 26.0   # brow step (deg); above it is the dome


def skull_mask(proj):
    """The skull's red cranium on the dome (closed over so its light cracks are inside). Only there are
    the photo's dark worn tones kept; elsewhere on the dome its shadowed white paint (grey-beige patches
    beside the skull) is flattened to clean white like the rest of the helmet."""
    r, g = proj[..., 0], proj[..., 1]
    lum = proj @ np.array([0.3, 0.5, 0.2], np.float32)
    red = ((r - proj[..., 2]) > 35) & (g / np.maximum(r, 1) < 0.55) & (lum < 130)
    im = Image.fromarray((red * 255).astype(np.uint8))
    im = im.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(35)).filter(ImageFilter.MinFilter(25))
    m = np.asarray(im) > 0
    # fill holes (the cranium's lighter worn areas): whatever the outside can't reach is inside
    out = np.zeros_like(m); out[0, :] = out[-1, :] = out[:, 0] = out[:, -1] = True; out &= ~m
    while True:
        n = out | ((np.roll(out, 1, 0) | np.roll(out, -1, 0) | np.roll(out, 1, 1) | np.roll(out, -1, 1)) & ~m)
        if (n == out).all():
            break
        out = n
    im = Image.fromarray((~out * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))
    return (np.asarray(im) > 0)[..., None]


CREST_HALF_W = 0.68   # footprint of the removed crest (reshape_helmet.py): |x| < 0.53, z > 72.08, plus margin
CREST_Z = 71.9


def fill_crest(img, pos, mask):
    """The crest on top of the dome was removed from the mesh, but the reference photo still has its
    dark stripe, which now lands flat on the shell. Paint the footprint over from the surrounding
    paint: grow inwards from the edges (within the UV islands), then smooth only inside the hole."""
    hole = mask & (np.abs(pos[..., 0] - C.CENTER[0]) < CREST_HALF_W) & (pos[..., 2] > CREST_Z)
    # the stripe is dark grey; the skull's red cranium reaches into the footprint at the front and stays
    red = (img[..., 0] - img[..., 2]) > 30
    red = np.asarray(Image.fromarray((red * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(5))) > 0
    hole &= ~(red & (pos[..., 1] < -2.0))     # cranium is only at the front end of the crest
    # fill from the surrounding white paint only: blending in the skull's or the claw marks' red
    # smears a blurry brown blob where they meet the footprint
    paint_red = (img[..., 0] - img[..., 2]) > 30
    have = mask & ~hole & ~paint_red
    out = img.copy(); filled = have.copy()
    while True:
        acc = np.zeros_like(out); cnt = np.zeros(mask.shape, np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            h = np.roll(filled, (dy, dx), (0, 1)); acc += np.roll(out, (dy, dx), (0, 1)) * h[..., None]; cnt += h
        grow = hole & ~filled & (cnt > 0)
        if not grow.any():
            break
        out[grow] = acc[grow] / cnt[grow][:, None]
        filled |= grow
    # smooth the streaks the onion-peel fill leaves, keeping the edge pixels as boundary condition
    soft = hole & filled
    for _ in range(60):
        acc = np.zeros_like(out); cnt = np.zeros(mask.shape, np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            h = np.roll(mask & filled & ~paint_red, (dy, dx), (0, 1)); acc += np.roll(out, (dy, dx), (0, 1)) * h[..., None]; cnt += h
        upd = soft & (cnt > 0)
        out[upd] = acc[upd] / cnt[upd][:, None]
    print(f"crest footprint repainted: {int(soft.sum())} texels")
    return out


LENS_LINE_W = 0.15      # red outline width along the visor glass (model units; = the projected line along the bottom)
LENS_RED = np.array([88, 26, 22], np.float32)   # measured on the projected line along the bottom of the lenses
LENS_RED_VAR = 0.25     # ... whose worn paint varies about this much (relative std); mottle the drawn line to match
LENS_END_W = 0.22       # line width round the outer ends (that face turns away from a front view, so it's widened)
LENS_LINE_X0, LENS_LINE_X1 = 2.0, 2.3   # line drawn where |x| > X1, fading in from X0
LENS_LIP = 0.17         # around the outer ends the glass sits in a recessed lip this wide: the red covers the lip
LENS_LIP_X0, LENS_LIP_X1 = 2.75, 2.9    # and carries on onto the helmet face (eased in towards the ends)
LENS_CLEAR_W = 0.60     # beyond the line, the smeared bevel around the outer ends is painted white out to here
LENS_CLEAR_X0, LENS_CLEAR_X1 = 2.75, 2.9   # ... only around the ends proper (nearest outline point |x| > X1)
LENS_LINE_AA = 0.02


def seg_closest(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    q = a + t[:, None] * ab
    return np.linalg.norm(p - q, axis=1), q


def lens_outline(img, pos, mask, shade, hv):
    """The outer ends of the visor wrap round the helmet at a grazing angle to the reference camera, so
    the photo's thin red line there projects as a wide streaky smear over the lip/bevel around the glass.
    Redraw the outline crisply (same red and width as the projected line along the bottom of the lenses):
    along the top/bottom right at the glass, round the ends over the recessed lip and onto the helmet
    face. The bevel beyond the line is painted white there."""
    loop = PA.lens_loop(hv)
    lo, hi = loop.min(0) - 0.6, loop.max(0) + 0.6
    sel = mask & np.all((pos > lo) & (pos < hi), -1)
    p = pos[sel].astype(np.float64)
    d = np.full(len(p), np.inf); qx = np.zeros(len(p))
    for a, b in zip(loop, np.roll(loop, -1, 0)):
        if max(abs(a[0]), abs(b[0])) < LENS_LINE_X0:
            continue
        dd, q = seg_closest(p, a, b)
        near = dd < d
        d[near] = dd[near]; qx[near] = np.abs(q[near, 0])
    ramp = lambda v, v0, v1: np.clip((v - v0) / (v1 - v0), 0, 1)
    off = LENS_LIP * ramp(qx, LENS_LIP_X0, LENS_LIP_X1)
    band = lambda v0, v1: np.clip((d - v0) / LENS_LINE_AA + 0.5, 0, 1) * np.clip((v1 - d) / LENS_LINE_AA + 0.5, 0, 1)
    w = LENS_LINE_W + (LENS_END_W - LENS_LINE_W) * ramp(qx, LENS_LIP_X0, LENS_LIP_X1)
    line = band(-1.0, off + w) * ramp(qx, LENS_LINE_X0, LENS_LINE_X1)   # from the glass edge, over the lip, to the face line
    clear = (1 - line) * np.clip((LENS_CLEAR_W - d) / 0.05 + 0.5, 0, 1) * ramp(qx, LENS_CLEAR_X0, LENS_CLEAR_X1)
    sh = shade[sel]
    out = img.copy()
    o = img[sel] * (1 - clear[:, None]) + PH.WHITE * sh * clear[:, None]
    # the base shading is very dark in the corner around the glass; keep the line red, only lightly shaded
    # mottle like the projected lining: blurred texel noise, a little stronger in the green/blue (wear)
    rng = np.random.default_rng(7)
    noise = np.asarray(Image.fromarray(((rng.standard_normal(mask.shape) * 40 + 128).clip(0, 255)).astype(np.uint8))
                       .filter(ImageFilter.GaussianBlur(1.0)), np.float32)
    noise = (noise - noise.mean()) / noise.std()
    red = LENS_RED * (1 + LENS_RED_VAR * noise[sel][:, None] * np.array([1.0, 1.3, 1.3], np.float32))
    out[sel] = o * (1 - line[:, None]) + red * np.clip(sh, 0.85, 1.05) * line[:, None]
    print(f"lens outline: {int((line > 0.5).sum())} texels red, {int((clear > 0.5).sum())} cleared")
    return out


def pad_islands(img, mask, n):
    """Grow painted colour n texels past the UV island edges so filtering/mipmaps don't pull in
    unpainted stock texels (shows as a light line along UV seams, e.g. down the back of the head)."""
    img = img.copy(); have = mask.copy()
    for _ in range(n):
        acc = np.zeros_like(img); cnt = np.zeros(mask.shape, np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            h = np.roll(have, (dy, dx), (0, 1)); acc += np.roll(img, (dy, dx), (0, 1)) * h[..., None]; cnt += h
        grow = (~have) & (cnt > 0)
        img[grow] = acc[grow] / cnt[grow][:, None]
        have |= grow
    return img


def main():
    ref = np.asarray(Image.open(REFD / "helmet_ref.png").convert("RGB")).astype(np.float32)
    gain = tone(ref)
    print(f"reference brightness gain x{gain:.2f}")

    stock = np.asarray(Image.open(ROOT / "textures/original/helmet.png").convert("RGB")).astype(np.float32)
    S = stock.shape[0]
    M = mdlmesh.load(ROOT / "addon/models/signalshock/signalshock.mdl")
    pos, nrm, mask = raster.bake_uv(M["helmet"], S)
    az, el = C.az_el(pos)

    cd, wd = load("proj_color.png"), load("proj_weight.png", True)[..., None] / 255
    cm, wm = load("proj_color_mirror.png"), load("proj_weight_mirror.png", True)[..., None] / 255
    # soften weight edges so seams don't show
    blur = lambda w: np.asarray(Image.fromarray((w[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2))).astype(np.float32)[..., None] / 255
    wd, wm = np.minimum(wd, blur(wd)), np.minimum(wm, blur(wm))
    wm = wm * (1 - wd)
    alpha = np.clip(wd + wm, 0, 1)
    proj = (cd * wd + cm * wm) / np.maximum(wd + wm, 1e-4)
    # dome above the brow: keep the cranium's dark/worn tones when cleaning up reflections
    zone = (mask & (el > DOME_EL) & (np.abs(az) < 115))[..., None]
    proj = softclip(proj * gain)
    # light unsharp mask to recover crispness lost in projection
    pim = Image.fromarray(np.clip(proj, 0, 255).astype(np.uint8)).filter(ImageFilter.UnsharpMask(radius=2, percent=60, threshold=2))
    proj = np.asarray(pim).astype(np.float32)

    # ---- fill for the parts the reference can't see (back of the head)
    fill = PH.back_fill(stock, pos, mask)

    shade = PH.stock_shade(stock)
    proj = clean_projection(proj, shade, zone, zone & skull_mask(proj))

    out = fill * (1 - alpha) + proj * alpha
    out = fill_crest(out, pos, mask)
    out = lens_outline(out, pos, mask, shade, M["hvisor"])
    final = np.where(mask[..., None], out, stock)
    final = pad_islands(final, mask, 8)
    Image.fromarray(np.clip(final, 0, 255).astype(np.uint8)).save(ROOT / "textures/helmet.png")
    print("wrote textures/helmet.png  (projected coverage %.0f%% of helmet texels)" % (100 * (alpha[..., 0][mask] > 0.5).mean()))


if __name__ == "__main__":
    main()
