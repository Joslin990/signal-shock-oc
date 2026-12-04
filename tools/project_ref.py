"""Project the reference helmet image onto the helmet texture.

1. landmark pairs: (azimuth, elevation) on the model  <->  (x, y) pixel in the reference
2. fit an affine camera (2x4) to them, then a thin-plate-spline correction so landmarks match exactly
3. for every helmet texel visible from that camera, sample the reference colour

Outputs (textures/reference/): proj_color.png, proj_weight.png, and an overlay for checking.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).parent))
import canvas as C  # noqa: E402
import mdlmesh  # noqa: E402
import raster  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "textures/reference/helmet_ref.png"
OUT = ROOT / "textures/reference"

# (az, el)  ->  (x, y) in helmet_ref.png
LANDMARKS = [
    ((-55, 23), (212, 305)),   # visor top, outer corner (viewer's left)
    ((53, 23), (553, 313)),    # visor top, outer corner (viewer's right)
    ((0, 23), (436, 309)),     # visor top centre (skull teeth)
    ((-50, 4), (222, 388)),    # visor lower edge, outer left
    ((50, 4), (553, 376)),     # visor lower edge, outer right
    ((-12, 4), (392, 343)),    # visor lower edge meets T (left)
    ((12, 4), (466, 343)),     # visor lower edge meets T (right)
    ((0, -12), (432, 463)),    # bottom of the T at the mouth grille
    ((-35, -27), (275, 530)),  # grille end left
    ((35, -27), (532, 512)),   # grille end right
    ((-21, -40), (338, 685)),  # breather centre left
    ((21, -40), (512, 668)),   # breather centre right
]


def surface_point(pos, mask, az0, el0):
    az, el = C.az_el(pos)
    r = np.linalg.norm(pos - C.CENTER, axis=-1)
    sel = mask & (np.abs(az - az0) < 1.5) & (np.abs(el - el0) < 1.5)
    if not sel.any():
        raise SystemExit(f"no surface at az={az0} el={el0}")
    rr = np.where(sel, r, -1)
    thr = rr.max() - 0.15  # outermost shell only
    pick = sel & (r >= thr)
    return pos[pick].mean(0)


def _norm(pts):
    c = pts.mean(0); s = np.sqrt(2 if pts.shape[1] == 2 else 3) / np.linalg.norm(pts - c, axis=1).mean()
    T = np.eye(pts.shape[1] + 1); T[:-1, :-1] *= s; T[:-1, -1] = -s * c
    return T


def fit_dlt(X, x):
    """Perspective 3x4 camera from >= 6 correspondences (normalised DLT)."""
    T2, T3 = _norm(x), _norm(X)
    xh = (T2 @ np.hstack([x, np.ones((len(x), 1))]).T).T
    Xh = (T3 @ np.hstack([X, np.ones((len(X), 1))]).T).T
    A = []
    for (u, v, _), Xi in zip(xh, Xh):
        A.append(np.r_[Xi, np.zeros(4), -u * Xi])
        A.append(np.r_[np.zeros(4), Xi, -v * Xi])
    _, _, Vt = np.linalg.svd(np.array(A))
    P = Vt[-1].reshape(3, 4)
    P = np.linalg.inv(T2) @ P @ T3
    if (P @ np.r_[X[0], 1])[2] < 0:
        P = -P
    return P


def cam_matrix(yaw, pitch, roll, dist, target):
    """Rotation/translation for a camera orbiting `target` (yaw 0 = in front of the face, +yaw = towards model -X side)."""
    y, p, r = np.radians([yaw, pitch, roll])
    # camera position
    fwd_dir = np.array([-np.sin(y) * np.cos(p), -np.cos(y) * np.cos(p), np.sin(p)])  # from target to camera
    cpos = target + fwd_dir * dist
    z = -fwd_dir                                   # viewing direction
    xr = np.cross(z, [0, 0, 1.0]); xr /= np.linalg.norm(xr)  # right
    yu = np.cross(xr, z)                            # up
    c, s_ = np.cos(r), np.sin(r)
    xr, yu = c * xr + s_ * yu, -s_ * xr + c * yu
    Rm = np.stack([xr, -yu, z])                     # image x right, image y down, depth
    return Rm, -Rm @ cpos


def search_camera(X, x, verts, rmask, target):
    RH, RW = rmask.shape
    small = 4
    rm_s = rmask[::small, ::small]
    best = None
    def evaluate(yaw, pitch, roll, dist):
        Rm, t = cam_matrix(yaw, pitch, roll, dist, target)
        q = X @ Rm.T + t
        a = q[:, :2] / q[:, 2:3]
        # solve u = f*a + c  (shared f, separate cx, cy)
        A = np.zeros((2 * len(a), 3)); A[0::2, 0] = a[:, 0]; A[0::2, 1] = 1; A[1::2, 0] = a[:, 1]; A[1::2, 2] = 1
        sol, *_ = np.linalg.lstsq(A, x.reshape(-1), rcond=None)
        f, cx, cy = sol
        if f <= 0:
            return None
        lm = np.sqrt((((A @ sol).reshape(-1, 2) - x) ** 2).sum(1).mean())
        qv = verts @ Rm.T + t
        if (qv[..., 2] <= 0.5).any():
            return None
        uv = (qv[..., :2] / qv[..., 2:3] * f + [cx, cy]) / small
        mi = Image.new("L", (rm_s.shape[1], rm_s.shape[0]), 0); dr = ImageDraw.Draw(mi)
        for tri in uv:
            dr.polygon([tuple(v) for v in tri], fill=255)
        m = np.asarray(mi) > 0
        iou = (m & rm_s).sum() / max((m | rm_s).sum(), 1)
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
        return lm + 120 * (1 - iou), lm, iou, K @ np.hstack([Rm, t[:, None]])
    grid = [(yw, pt, rl, ds) for yw in range(0, 50, 5) for pt in range(-10, 31, 5) for rl in (-6, 0, 6) for ds in (35, 60, 110, 250)]
    for g in grid:
        r = evaluate(*g)
        if r and (best is None or r[0] < best[0][0]):
            best = (r, g)
    # local refinement
    g = list(best[1]); step = [1.5, 1.5, 1.5, 0.15]
    for _ in range(4):
        improved = True
        while improved:
            improved = False
            for k in range(4):
                for sgn in (-1, 1):
                    gg = g.copy()
                    gg[k] = gg[k] * (1 + sgn * step[3]) if k == 3 else gg[k] + sgn * step[k]
                    r = evaluate(*gg)
                    if r and r[0] < best[0][0]:
                        best = (r, tuple(gg)); g = gg; improved = True
        step = [s_ / 2 for s_ in step]
    (score, lm, iou, P), g = best
    print(f"camera yaw={g[0]:.1f} pitch={g[1]:.1f} roll={g[2]:.1f} dist={g[3]:.0f}  landmark rms={lm:.1f}px  silhouette IoU={iou:.3f}")
    return P


def project(P, Q):
    h = Q @ P[:, :3].T + P[:, 3]
    return h[..., :2] / h[..., 2:3], h[..., 2]


def tps_fit(src, dst, reg=1.0):
    n = len(src)
    d = np.linalg.norm(src[:, None] - src[None], axis=-1)
    K = np.where(d > 0, d ** 2 * np.log(d + 1e-12), 0) + reg * np.eye(n)
    Pm = np.hstack([np.ones((n, 1)), src])
    L = np.zeros((n + 3, n + 3)); L[:n, :n] = K; L[:n, n:] = Pm; L[n:, :n] = Pm.T
    Y = np.zeros((n + 3, 2)); Y[:n] = dst - src
    return src, np.linalg.solve(L, Y)


def tps_apply(model, pts):
    src, W = model
    sh = pts.shape; p = pts.reshape(-1, 2)
    d = np.linalg.norm(p[:, None] - src[None], axis=-1)
    U = np.where(d > 0, d ** 2 * np.log(d + 1e-12), 0)
    off = U @ W[:-3] + W[-3] + p @ W[-2:]
    return (p + off).reshape(sh)


def main():
    ref = np.asarray(Image.open(REF).convert("RGB")).astype(np.float32)
    RH, RW, _ = ref.shape
    M = mdlmesh.load(ROOT / "addon/models/signalshock/signalshock.mdl")
    h = M["helmet"]
    S = 1024
    pos, nrm, mask = raster.bake_uv(h, S)

    X = np.array([surface_point(pos, mask, a, e) for (a, e), _ in LANDMARKS])
    x = np.array([p for _, p in LANDMARKS], float)
    bg = np.median(np.concatenate([ref[:20, :20].reshape(-1, 3), ref[-20:, -20:].reshape(-1, 3)]), 0)
    rmask = np.abs(ref - bg).max(-1) > 12
    rmask = np.asarray(Image.fromarray((rmask * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(9)).filter(ImageFilter.MaxFilter(9))) > 0
    verts = h["pos"][::2]
    Image.fromarray((rmask * 255).astype(np.uint8)).save(OUT / "ref_mask.png")
    P = search_camera(X, x, verts, rmask, C.CENTER)
    proj = lambda Q: project(P, Q)[0]
    res = proj(X) - x
    print("affine residual px:", np.round(np.linalg.norm(res, axis=1), 1), "rms", np.sqrt((res ** 2).sum(1).mean()).round(1))
    # silhouette correspondences (image space): model outline under the fitted camera <-> reference outline
    _, mmask, _ = raster.rasterize(proj(h["pos"]).astype(np.float64), project(P, h["pos"])[1],
                                   np.zeros(h["pos"].shape[:2] + (1,), np.float32), RW, RH)
    def outline(m, n=48):
        ys, xs = np.nonzero(m); c = np.array([xs.mean(), ys.mean()])
        pts = []
        for t in np.linspace(0, 2 * np.pi, n, endpoint=False):
            dv = np.array([np.cos(t), np.sin(t)])
            r = np.arange(0, 800, 0.5)
            q = (c + r[:, None] * dv).round().astype(int)
            ok = (q[:, 0] >= 0) & (q[:, 0] < m.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < m.shape[0])
            q = q[ok]; inside = m[q[:, 1], q[:, 0]]
            pts.append(q[np.nonzero(inside)[0].max()] if inside.any() else c)
        return np.array(pts, float), c
    ms, mc = outline(mmask); rs, rc = outline(rmask)
    reg = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
    tps = tps_fit(np.vstack([proj(X), ms]), np.vstack([x, rs]), reg=reg)
    print("silhouette mean offset px:", np.linalg.norm(ms - rs, axis=1).mean().round(1))

    # camera centre = null space of P
    _, _, Vt = np.linalg.svd(P); Cc = Vt[-1]; Cc = Cc[:3] / Cc[3]
    print("camera centre:", Cc.round(1), "distance", np.linalg.norm(Cc - C.CENTER).round(1))

    # depth buffer of the helmet as seen by the reference camera
    tri_xy = tps_apply(tps, proj(h["pos"]))
    depth = project(P, h["pos"])[1]
    _, _, zbuf = raster.rasterize(tri_xy.astype(np.float64), depth, np.zeros(h["pos"].shape[:2] + (1,), np.float32), RW, RH)

    tol = float(__import__("os").environ.get("SS_TOL", "0.015")) * np.median(project(P, pos)[1][mask])

    def sample(ps, ns):
        txy = tps_apply(tps, proj(ps))
        tz = project(P, ps)[1]
        xi = np.clip(np.round(txy[..., 0]).astype(int), 0, RW - 1)
        yi = np.clip(np.round(txy[..., 1]).astype(int), 0, RH - 1)
        inside = (txy[..., 0] >= 0) & (txy[..., 0] < RW - 1) & (txy[..., 1] >= 0) & (txy[..., 1] < RH - 1)
        visible = mask & inside & (tz <= zbuf[yi, xi] + tol) & rmask[yi, xi]
        vdir = Cc - ps; vdir /= np.linalg.norm(vdir, axis=-1, keepdims=True)
        facing = np.clip((((ns * vdir).sum(-1)) - 0.06) / 0.24, 0, 1)
        weight = np.where(visible, facing, 0)
        fx, fy = np.clip(txy[..., 0], 0, RW - 1.001), np.clip(txy[..., 1], 0, RH - 1.001)
        x0, y0 = fx.astype(int), fy.astype(int); ax, ay = (fx - x0)[..., None], (fy - y0)[..., None]
        col = (ref[y0, x0] * (1 - ax) * (1 - ay) + ref[y0, x0 + 1] * ax * (1 - ay)
               + ref[y0 + 1, x0] * (1 - ax) * ay + ref[y0 + 1, x0 + 1] * ax * ay)
        return col, weight

    flip = np.array([-1.0, 1.0, 1.0])
    for tag, (ps, ns) in {"": (pos, nrm), "_mirror": (pos * flip + [2 * C.CENTER[0], 0, 0], nrm * flip)}.items():
        col, weight = sample(ps, ns)
        Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)).save(OUT / f"proj_color{tag}.png")
        Image.fromarray((weight * 255).astype(np.uint8)).save(OUT / f"proj_weight{tag}.png")
        print(f"visible texels{tag}:", int((weight > 0.5).sum()))
    np.savez(OUT / "proj_camera.npz", P=P, C=Cc, src=tps[0], W=tps[1])


if __name__ == "__main__":
    main()
