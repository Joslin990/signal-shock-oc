"""Project helmet_ref.png onto the (reshaped) helmet, tightly aligned to the reference.

Same camera as before (textures/reference/proj_camera.npz -> P), but a new image-space correction
(thin-plate spline) fitted to:
  - the 12 landmarks of project_ref.LANDMARKS
  - the helmet outline (model under P vs reference silhouette)
  - the visor glass top edge: reference y~306 at the sides, ~318 under the skull's jaw plate
  - the visor glass lower outline (outer bottom corner -> T-stem tip, both lenses): the model's lenses
    are shallower than the reference glass, so without this the photo's dark glass lands on the
    helmet below/beside them and the red outline sits a band's width away from the lens
The old fit missed the landmarks by ~21px on average (the skull's teeth ended up on the glass);
this one fits them to ~2px.

The skull's middle teeth are shortened in the sampled image (shorten_teeth), leaving the outer two as
fangs; the alignment uses the unedited reference.

Previous outputs are kept in textures/reference/_prev_projection/.
Outputs: proj_color.png, proj_weight.png, proj_color_mirror.png, proj_weight_mirror.png, proj_camera.npz
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).parent))
import canvas as C  # noqa: E402
import mdlmesh  # noqa: E402
import project_ref as PR  # noqa: E402
import raster  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REFD = ROOT / "textures/reference"
PREV = REFD / "_prev_projection"

TPS_REG = 15.0
DOME_EL = 26.0          # brow step; above it is the dome
DOME_EDGE = 5           # px kept away from the reference silhouette edge on the dome
GLASS_TOP_SIDE_Y, GLASS_TOP_JAW_Y = 306.0, 318.0
JAW_X0, JAW_X1, JAW_FADE = 385.0, 470.0, 14.0     # jaw plate columns in helmet_ref.png
GLASS_SEED = (290, 330)                         # (x, y) inside the reference's visor glass
GLASS_BOX = (200, 300, 600, 461)                # x0, y0, x1, y1 search box (y1: above the shadow flaring onto the chin bar)
GLASS_N = 24                                    # correspondences per lens along its lower outline
# skull teeth: the middle ones are shortened (squashed up towards the mouth, tips kept rounded, the white
# jaw plate filled in below); the outer tooth on each side keeps its length, so they read as fangs
TEETH_X0, TEETH_X1 = 409, 455                   # columns of the middle teeth in helmet_ref.png (fangs outside)
TEETH_TOP, TEETH_BOT = 288, 319                 # mouth line .. bottom of the jaw plate
TEETH_SCALE = 0.65                              # middle teeth keep this fraction of their length


def shorten_teeth(ref):
    out = ref.copy()
    cols = slice(TEETH_X0, TEETH_X1)
    for y in range(TEETH_TOP, TEETH_BOT + 1):
        src = min(TEETH_TOP + (y - TEETH_TOP) / TEETH_SCALE, TEETH_BOT)
        y0 = int(src); a = src - y0; y1 = min(y0 + 1, TEETH_BOT)
        out[y, cols] = ref[y0, cols] * (1 - a) + ref[y1, cols] * a
    return out


def _flood(seed_mask, allowed):
    m = seed_mask
    while True:
        n = m | ((np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)) & allowed)
        if (n == m).all():
            return m
        m = n


def ref_glass_mask(ref):
    """Visor glass in helmet_ref.png: dark brown/black, but not the dark (shadowed) red outline around
    it, whose green is well below its red."""
    r, g = ref[..., 0], ref[..., 1]
    lum = ref @ np.array([0.3, 0.5, 0.2], np.float32)
    cand = (ref.max(-1) < 16) | ((g / np.maximum(r, 1) > 0.7) & (lum < 75) & (ref.max(-1) < 95))
    yy, xx = np.mgrid[:ref.shape[0], :ref.shape[1]]
    x0, y0, x1, y1 = GLASS_BOX
    cand &= (yy > y0) & (yy < y1) & (xx > x0) & (xx < x1)
    seed = np.zeros_like(cand); seed[GLASS_SEED[1], GLASS_SEED[0]] = True
    m = _flood(seed, cand)
    border = np.zeros_like(m); border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    return ~_flood(border & ~m, ~m)                  # fill holes (reflections inside the glass)


def trace_contour(m):
    """Ordered outer boundary pixels (x, y) of a single blob (Moore-neighbour tracing)."""
    ys, xs = np.nonzero(m)
    i = np.lexsort((xs, ys))[0]
    start = (xs[i], ys[i])
    nb = [(-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1)]
    inside = lambda p: 0 <= p[1] < m.shape[0] and 0 <= p[0] < m.shape[1] and m[p[1], p[0]]
    pts, cur, back = [start], start, 0            # came from the west of the start pixel
    for _ in range(4 * m.sum()):
        for k in range(8):
            d = nb[(back + k) % 8]
            p = (cur[0] + d[0], cur[1] + d[1])
            if inside(p):
                b = nb[(back + k - 1) % 8]
                back = nb.index((cur[0] + b[0] - p[0], cur[1] + b[1] - p[1]))
                cur = p
                break
        if cur == start:
            break
        pts.append(cur)
    return np.array(pts, float)


def lower_chains(poly):
    """From a closed outline (N,2) in reference pixels, the left and right lower chains, each running
    from the lens's outer bottom corner to the T-stem tip without passing over the top edge.
    Returns two lists of indices into poly."""
    n = len(poly); x, y = poly[:, 0], poly[:, 1]
    top = int(np.argmin(y))
    tip_y = y.max()
    out = []
    for side, corner in (("L", int(np.argmax(y - x))), ("R", int(np.argmax(y + 1.5 * x)))):
        near = np.nonzero(y >= tip_y - 1.5)[0]
        tip = int(near[np.argmin(x[near])] if side == "L" else near[np.argmax(x[near])])
        fwd = [(corner + k) % n for k in range((tip - corner) % n + 1)]
        bwd = [(corner - k) % n for k in range((corner - tip) % n + 1)]
        out.append(bwd if top in fwd else fwd)
    return out


def resample(poly, idx, n):
    """n points spread by arc length along poly[idx]; returns (points, arc parameters in [0, 1])."""
    q = poly[idx]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], -1), s / s[-1]


def lens_loop(hv):
    """The visor glass mesh's open-edge loop (its outline), ordered, as model-space points."""
    key = hv["pos"].reshape(-1, 3).round(4)
    u, vid = np.unique(key, axis=0, return_inverse=True)
    vid = vid.reshape(-1, 3)
    cnt = {}
    for t in vid:
        for i in range(3):
            e = tuple(sorted((t[i], t[(i + 1) % 3])))
            cnt[e] = cnt.get(e, 0) + 1
    adj = {}
    for (a, b), c in cnt.items():
        if c == 1:
            adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    loop, prev = [next(iter(adj))], None
    while True:
        nx = [v for v in adj[loop[-1]] if v != prev and v != loop[0]] if len(loop) > 1 else adj[loop[0]][:1]
        if not nx:
            break
        prev = loop[-1]; loop.append(nx[0])
    return u[loop].astype(np.float64)


def lens_pairs(ref, proj, tps_old):
    """Correspondences pinning the reference glass's lower outline onto the model lens outline."""
    gm = ref_glass_mask(ref)
    rc = trace_contour(gm)
    loop = lens_loop_cache["loop"]
    # densify the model loop so arc-length interpolation in 3D is smooth
    dense = []
    for a, b in zip(loop, np.roll(loop, -1, 0)):
        dense.extend(a + (b - a) * t for t in np.linspace(0, 1, 8, endpoint=False))
    dense = np.array(dense)
    mc = PR.tps_apply(tps_old, proj(dense))        # where the lens outline lands under the old fit
    src, dst = [], []
    for ri, mi in zip(lower_chains(rc), lower_chains(mc)):
        d, _ = resample(rc, ri, GLASS_N)
        _, sm = resample(mc, mi, GLASS_N)
        t = np.linspace(0, 1, GLASS_N)
        q = dense[mi]
        p3 = np.stack([np.interp(t, sm, q[:, k]) for k in range(3)], -1)
        src.append(proj(p3)); dst.append(d)
    return np.vstack(src), np.vstack(dst), gm


lens_loop_cache = {}


def outline(m, c, n=48):
    out = []
    for t in np.linspace(0, 2 * np.pi, n, endpoint=False):
        dv = np.array([np.cos(t), np.sin(t)]); r = np.arange(0, 800, 0.5)
        q = (c + r[:, None] * dv).round().astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 0] < m.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < m.shape[0])
        q = q[ok]; inside = m[q[:, 1], q[:, 0]]
        out.append(q[np.nonzero(inside)[0].max()] if inside.any() else c)
    return np.array(out, float)


def main():
    ref = np.asarray(Image.open(PR.REF).convert("RGB")).astype(np.float32)
    RH, RW, _ = ref.shape
    # proper silhouette (background flood-filled from the border); the old ref_mask.png marked every
    # dark area of the helmet (cranium, visor, shadows) as background
    rmask = np.asarray(Image.open(REFD / "ref_silhouette.png")) > 0
    # dome sampling stays a few px inside the silhouette: the edge pixels are blended with the dark
    # background and would be stretched across the (grazing) top of the head as a dark red smear
    rmask_dome = np.asarray(Image.fromarray((rmask * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(2 * DOME_EDGE + 1))) > 0
    cam = np.load(PREV / "proj_camera.npz")
    P, Cc, tps_old = cam["P"], cam["C"], (cam["src"], cam["W"])
    M = mdlmesh.load(ROOT / "addon/models/signalshock/signalshock.mdl")
    h, hv = M["helmet"], M["hvisor"]
    pos, nrm, mask = raster.bake_uv(h, 1024)
    proj = lambda Q: PR.project(P, Q)[0]

    # ---- correspondences
    X = np.array([PR.surface_point(pos, mask, a, e) for (a, e), _ in PR.LANDMARKS])
    x = np.array([p for _, p in PR.LANDMARKS], float)
    allp = np.concatenate([h["pos"], hv["pos"]])
    _, mm, _ = raster.rasterize(proj(allp).astype(np.float64), PR.project(P, allp)[1],
                                np.zeros(allp.shape[:2] + (1,), np.float32), RW, RH)
    ys, xs = np.nonzero(rmask); c = np.array([xs.mean(), ys.mean()])
    rs, ms = outline(rmask, c), outline(mm, c)
    v = hv["pos"].reshape(-1, 3); vaz, vel = C.az_el(v)
    gp, gt = [], []
    for a in np.arange(-50, 51, 5.0):
        sel = np.abs(vaz - a) < 2.5
        if sel.sum() < 3:
            continue
        p = v[sel][np.argmax(v[sel][:, 2])]
        gx = PR.tps_apply(tps_old, proj(p[None]))[0, 0]
        w = np.clip(min(gx - (JAW_X0 - JAW_FADE), (JAW_X1 + JAW_FADE) - gx) / JAW_FADE, 0, 1)
        gp.append(p); gt.append((gx, GLASS_TOP_SIDE_Y + (GLASS_TOP_JAW_Y - GLASS_TOP_SIDE_Y) * w))
    gp, gt = np.array(gp), np.array(gt)

    lens_loop_cache["loop"] = lens_loop(hv)
    ls, ld, _ = lens_pairs(ref, proj, tps_old)

    src = np.vstack([proj(X), ms, proj(gp), ls]); dst = np.vstack([x, rs, gt, ld])
    tps = PR.tps_fit(src, dst, reg=TPS_REG)
    rms = lambda r: np.sqrt((r ** 2).sum(1).mean())
    res = PR.tps_apply(tps, src) - dst
    n1, n2, n3 = 12, 12 + len(ms), 12 + len(ms) + len(gp)
    fmt = "landmarks %.1f  outline %.1f  glass top %.1f  glass lower %.1f"
    print("residual px  " + fmt % (rms(res[:n1]), rms(res[n1:n2]), rms(res[n2:n3]), rms(res[n3:])))
    res_old = PR.tps_apply(tps_old, src) - dst
    print("(old fit     " + fmt % (rms(res_old[:n1]), rms(res_old[n1:n2]), rms(res_old[n2:n3]), rms(res_old[n3:])) + ")")

    # ---- sample (as project_ref)
    tri_xy = PR.tps_apply(tps, proj(h["pos"]))
    depth = PR.project(P, h["pos"])[1]
    _, _, zbuf = raster.rasterize(tri_xy.astype(np.float64), depth, np.zeros(h["pos"].shape[:2] + (1,), np.float32), RW, RH)
    tol = 0.015 * np.median(PR.project(P, pos)[1][mask])

    ref = shorten_teeth(ref)

    def sample(ps, ns):
        txy = PR.tps_apply(tps, proj(ps)); tz = PR.project(P, ps)[1]
        xi = np.clip(np.round(txy[..., 0]).astype(int), 0, RW - 1); yi = np.clip(np.round(txy[..., 1]).astype(int), 0, RH - 1)
        inside = (txy[..., 0] >= 0) & (txy[..., 0] < RW - 1) & (txy[..., 1] >= 0) & (txy[..., 1] < RH - 1)
        vdir = Cc - ps; vdir /= np.linalg.norm(vdir, axis=-1, keepdims=True)
        nv = (ns * vdir).sum(-1)
        visible = mask & inside & (tz <= zbuf[yi, xi] + tol) & rmask[yi, xi]
        facing = np.clip((nv - 0.06) / 0.24, 0, 1)
        # dome: the reference camera sees the top of the dome almost edge-on, so the cranium would only
        # get a sliver of weight there. The dome is convex (only the thin crest fin sticks out), so keep
        # the reference's colours right up to its silhouette and skip the occlusion test behind the fin.
        _, el_p = C.az_el(ps)
        dome = el_p > DOME_EL
        visible = np.where(dome, mask & inside & rmask_dome[yi, xi], visible)
        facing = np.where(dome, np.clip((nv + 0.02) / 0.1, 0, 1), facing)
        weight = np.where(visible, facing, 0)
        fx, fy = np.clip(txy[..., 0], 0, RW - 1.001), np.clip(txy[..., 1], 0, RH - 1.001)
        x0, y0 = fx.astype(int), fy.astype(int); ax, ay = (fx - x0)[..., None], (fy - y0)[..., None]
        col = (ref[y0, x0] * (1 - ax) * (1 - ay) + ref[y0, x0 + 1] * ax * (1 - ay)
               + ref[y0 + 1, x0] * (1 - ax) * ay + ref[y0 + 1, x0 + 1] * ax * ay)
        return col, weight

    flip = np.array([-1.0, 1.0, 1.0])
    for tag, (ps, ns) in {"": (pos, nrm), "_mirror": (pos * flip + [2 * C.CENTER[0], 0, 0], nrm * flip)}.items():
        col, weight = sample(ps, ns)
        Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)).save(REFD / f"proj_color{tag}.png")
        Image.fromarray((weight * 255).astype(np.uint8)).save(REFD / f"proj_weight{tag}.png")
        print(f"visible texels{tag}:", int((weight > 0.5).sum()))
    np.savez(REFD / "proj_camera.npz", P=P, C=Cc, src=tps[0], W=tps[1])


if __name__ == "__main__":
    main()
