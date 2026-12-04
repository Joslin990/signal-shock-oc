"""Tactical gear for the Signal Shock playermodel, built procedurally and fitted to the body.

Pieces (one bodygroup each): battle belt + pouches, plate carrier + mag/admin pouches, right drop-leg holster,
left thigh pouch, backpack + straps. Each is rigged to the playermodel's own skeleton (weights copied from the
nearest body vertex; pouches/holster/backpack rigid at their attach point) so the compiled model can be
bonemerged onto the player (see addon/lua/autorun/client/signalshock_gear.lua).

Outputs: tools/gear/build/*.smd + gear.qc, textures/gear/*.png (tiling), compiled into
addon/models/signalshock/signalshock_gear.* and addon/materials/signalshock/gear/*.
usage: python tools/gear/build_gear.py [--no-compile]
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
import mdlmesh  # noqa: E402
import mdlskel  # noqa: E402
import raster  # noqa: E402

MDL = ROOT / "addon/models/signalshock/signalshock.mdl"
BACKUP_VVD = ROOT / "_backup_model/signalshock.vvd"
BUILD = HERE / "build"
GMOD = Path(r"C:\Program Files (x86)\Steam\steamapps\common\GarrysMod")
TORSO_C = np.array([0.0, -1.2])          # torso axis (x, y); the model faces -y, its right side is -x

# texture tiling (model units per texture repeat)
TILE_CAMO, TILE_MOLLE, TILE_WEB = 8.0, 6.0, 4.0


# ======================================================================= body sampling
class Body:
    def __init__(self):
        M = mdlmesh.load(MDL)
        self.tris = np.concatenate([M["armor"]["pos"], M["suit"]["pos"]]).astype(np.float64)
        self.cent = self.tris.mean(1)
        self.bones = mdlskel.bones(MDL)
        self.bone_index = {b["name"]: i for i, b in enumerate(self.bones)}
        pos, w, b, nb = mdlskel.vertex_weights(MDL.with_suffix(".vvd"))
        self.vpos, self.vw, self.vb, self.vnb = pos.astype(np.float64), w, b, nb
        self.cache = {}

    def radial(self, origin, axis, d0, h0, h1, sel, nth=360, nh=200, extra=None):
        """Outer surface distance R(theta, h) around an axis. theta=0 along d0, positive toward axis x d0.
        `extra`: additional triangles (k,3,3) (e.g. other gear) that count as surface."""
        axis = np.asarray(axis, float); axis /= np.linalg.norm(axis)
        d0 = np.asarray(d0, float); d0 = d0 - axis * (d0 @ axis); d0 /= np.linalg.norm(d0)
        d1 = np.cross(axis, d0)
        T = self.tris[sel]
        if extra is not None and len(extra):
            T = np.concatenate([T, np.asarray(extra, float)])
        T = T - origin
        h = T @ axis
        th = np.arctan2(T @ d1, T @ d0)
        r = np.linalg.norm(T - h[..., None] * axis, axis=-1)
        wrap = (th.max(1) - th.min(1)) > np.pi
        th = np.where(wrap[:, None] & (th < 0), th + 2 * np.pi, th)
        zb = None; img = None
        for shift in (0.0, -2 * np.pi):
            xy = np.stack([(th + shift + np.pi) / (2 * np.pi) * nth, (h1 - h) / (h1 - h0) * nh], -1)
            img, _, zb = raster.rasterize(xy, (-r).astype(np.float32), np.zeros(T.shape[:2] + (1,), np.float32), nth, nh, zb, img)
        R = -zb
        R[~np.isfinite(R)] = np.nan
        return RadialMap(R, origin, axis, d0, d1, h0, h1)

    def weights_near(self, pts, allowed):
        """Weights of the nearest body vertex whose dominant bone is in `allowed` (names)."""
        ids = [self.bone_index[n] for n in allowed]
        ok = np.isin(self.vb[:, 0], ids) & (self.vw[:, 0] > 0.3)
        vp, vw, vb = self.vpos[ok], self.vw[ok], self.vb[ok]
        out_w = np.zeros((len(pts), 3), np.float32); out_b = np.zeros((len(pts), 3), int)
        for i in range(0, len(pts), 400):
            p = pts[i:i + 400]
            d = ((p[:, None, :] - vp[None]) ** 2).sum(-1)
            j = d.argmin(1)
            out_w[i:i + 400], out_b[i:i + 400] = vw[j], vb[j]
        # keep only allowed bones in the blend
        okb = np.isin(out_b, ids)
        out_w = np.where(okb, out_w, 0)
        out_w /= np.maximum(out_w.sum(1, keepdims=True), 1e-6)
        return out_w, out_b


class RadialMap:
    def __init__(self, R, origin, axis, d0, d1, h0, h1):
        self.R, self.o, self.a, self.d0, self.d1, self.h0, self.h1 = R, np.asarray(origin, float), axis, d0, d1, h0, h1
        self.nh, self.nth = R.shape
        # fill holes along theta then h (gaps in the mesh) by interpolation
        F = R.copy()
        for row in F:
            good = np.isfinite(row)
            if good.sum() > 2:
                idx = np.arange(len(row))
                row[~good] = np.interp(idx[~good], np.concatenate([idx[good] - len(row), idx[good], idx[good] + len(row)]),
                                       np.tile(row[good], 3))
        for col in F.T:
            good = np.isfinite(col)
            if good.sum() > 2:
                idx = np.arange(len(col))
                col[~good] = np.interp(idx[~good], idx[good], col[good])
        self.F = F

    def smoothed(self, sigma):
        if not sigma:
            return self.F
        cache = self.__dict__.setdefault("_sm", {})
        if sigma not in cache:
            k = np.arange(-int(3 * sigma) - 1, int(3 * sigma) + 2)
            g = np.exp(-0.5 * (k / sigma) ** 2); g /= g.sum()
            F = sum(w * np.roll(self.F, int(o), axis=1) for o, w in zip(k, g))          # theta wraps
            P = np.pad(F, ((len(k) // 2, len(k) // 2), (0, 0)), mode="edge")
            F = sum(w * P[i:i + F.shape[0]] for i, w in enumerate(g))
            cache[sigma] = F
        return cache[sigma]

    def r(self, th, h, smooth=0):
        th = np.asarray(th, float); h = np.asarray(h, float)
        x = (np.mod(th + np.pi, 2 * np.pi)) / (2 * np.pi) * self.nth - 0.5
        y = (self.h1 - h) / (self.h1 - self.h0) * self.nh - 0.5
        F = self.smoothed(smooth)
        x0 = np.floor(x).astype(int); y0 = np.clip(np.floor(y).astype(int), 0, self.nh - 2)
        ax = x - x0; ay = np.clip(y - y0, 0, 1)
        x0m, x1m = x0 % self.nth, (x0 + 1) % self.nth
        v = (F[y0, x0m] * (1 - ax) * (1 - ay) + F[y0, x1m] * ax * (1 - ay) + F[y0 + 1, x0m] * (1 - ax) * ay + F[y0 + 1, x1m] * ax * ay)
        return v

    def point(self, th, h, off=0.0, smooth=0):
        th = np.asarray(th, float); h = np.asarray(h, float)
        rr = self.r(th, h, smooth) + off
        d = np.cos(th)[..., None] * self.d0 + np.sin(th)[..., None] * self.d1
        return self.o + h[..., None] * self.a + rr[..., None] * d

    def theta_of(self, p):
        q = np.asarray(p, float) - self.o
        return np.arctan2(q @ self.d1, q @ self.d0)

    def wrapped(self, band=None):
        """Surface a strap/band under tension rests on: each height's cross-section replaced by its convex hull
        (bridges dents instead of following them). With band=(h0, h1) the rows inside that span are also bridged
        vertically (per-theta upper envelope), like a stiff band of that height."""
        F = self.F.copy()
        th = (np.arange(self.nth) + 0.5) / self.nth * 2 * np.pi - np.pi
        for i in range(self.nh):
            row = F[i]
            if not np.isfinite(row).all():
                continue
            F[i] = ray_to_hull(convex_hull_2d(np.stack([row * np.cos(th), row * np.sin(th)], 1)), th)
        if band is not None:
            h = self.h1 - (np.arange(self.nh) + 0.5) / self.nh * (self.h1 - self.h0)
            idx = np.where((h >= band[0] - 0.4) & (h <= band[1] + 0.4))[0]
            for j in range(self.nth):
                F[idx, j] = upper_envelope(h[idx], F[idx, j])
        out = object.__new__(RadialMap)
        out.__dict__.update({k: v for k, v in self.__dict__.items() if k != "_sm"})
        out.F = F
        return out


# ======================================================================= tension / hull helpers
def convex_hull_2d(P):
    """Monotone chain; returns the hull vertices counter-clockwise."""
    P = np.asarray(P, float)
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, up = half(P), half(P[::-1])
    return np.array(lo[:-1] + up[:-1])


def ray_to_hull(poly, ang):
    """Distance from the origin (inside the CCW convex polygon) to its boundary along each angle."""
    e = np.roll(poly, -1, 0) - poly
    n = np.stack([e[:, 1], -e[:, 0]], 1); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    c = (n * poly).sum(1)
    nd = np.stack([np.cos(ang), np.sin(ang)], 1) @ n.T
    ok = nd > 1e-9
    return np.where(ok, c[None] / np.where(ok, nd, 1.0), np.inf).min(1)


def upper_envelope(x, y):
    """Upper concave hull of samples y(x), evaluated back at x."""
    o = np.argsort(x); xs, ys = x[o], y[o]
    h = []
    for p in zip(xs, ys):
        while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) >= 0:
            h.pop()
        h.append(p)
    h = np.array(h)
    return np.interp(x, h[:, 0], h[:, 1])


def hull_chain(P2, start, end, over):
    """Convex hull of 2D points, returning the boundary from the vertex nearest `start` to the one nearest `end`,
    going the way that passes `over` (a direction: the chain whose points reach furthest along it)."""
    H = convex_hull_2d(P2)
    i0 = np.argmin(((H - start) ** 2).sum(1)); i1 = np.argmin(((H - end) ** 2).sum(1))
    k = len(H)
    fwd = [H[(i0 + t) % k] for t in range((i1 - i0) % k + 1)]
    bwd = [H[(i0 - t) % k] for t in range((i0 - i1) % k + 1)]
    over = np.asarray(over, float)
    return np.array(max((fwd, bwd), key=lambda c: (np.array(c) @ over).max()))


def resample(path, n):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, path[:, k]) for k in range(path.shape[1])], 1)


def smooth_path(path, it=3):
    p = path.copy()
    for _ in range(it):
        p[1:-1] = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
    return p


def clustered(n, k=0.6):
    """n samples on [-1, 1], denser toward both ends (for rounded edges)."""
    t = np.linspace(-1, 1, n)
    return (1 - k) * t + k * np.sin(t * np.pi / 2)


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def back_depth(tris, x0, x1, z0, z1, res):
    """Rear depth map: for each (x, z) the largest y of the triangles (the model's back faces +y)."""
    tris = np.asarray(tris, float)
    keep = (tris[..., 1].max(1) > -1.0) & (tris[..., 0].max(1) > x0) & (tris[..., 0].min(1) < x1) & \
           (tris[..., 2].max(1) > z0) & (tris[..., 2].min(1) < z1)
    t = tris[keep]
    W, H = int(round((x1 - x0) / res)), int(round((z1 - z0) / res))
    xy = np.stack([(t[..., 0] - x0) / res, (z1 - t[..., 2]) / res], -1)
    _, _, zb = raster.rasterize(xy, (-t[..., 1]).astype(np.float32), np.zeros(t.shape[:2] + (1,), np.float32), W, H)
    Y = -zb.astype(np.float64)
    Y[~np.isfinite(Y)] = np.nan
    return Y


# ======================================================================= mesh building
class Mesh:
    def __init__(self):
        self.P, self.N, self.UV, self.tris, self.mats = [], [], [], [], []
        self.n = 0

    def add(self, P, N, UV, faces, mat):
        P = np.asarray(P, float).reshape(-1, 3); N = np.asarray(N, float).reshape(-1, 3); UV = np.asarray(UV, float).reshape(-1, 2)
        self.P.append(P); self.N.append(N); self.UV.append(UV)
        self.tris.append(np.asarray(faces, int).reshape(-1, 3) + self.n); self.mats += [mat] * len(faces)
        self.n += len(P)

    def arrays(self):
        return np.concatenate(self.P), np.concatenate(self.N), np.concatenate(self.UV), np.concatenate(self.tris), self.mats


def grid_faces(nu, nv, flip=False):
    i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing="ij")
    a = (i * nv + j).ravel(); b = ((i + 1) * nv + j).ravel(); c = ((i + 1) * nv + j + 1).ravel(); d = (i * nv + j + 1).ravel()
    f = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return f[:, ::-1] if flip else f


def grid_normals(G):
    du = np.gradient(G, axis=0); dv = np.gradient(G, axis=1)
    n = np.cross(du, dv)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def arclen_uv(G, tile_u, tile_v):
    du = np.linalg.norm(np.diff(G, axis=0), axis=-1); dv = np.linalg.norm(np.diff(G, axis=1), axis=-1)
    u = np.concatenate([np.zeros((1, G.shape[1])), np.cumsum(du, 0)], 0)
    v = np.concatenate([np.zeros((G.shape[0], 1)), np.cumsum(dv, 1)], 1)
    return np.stack([u / tile_u, v / tile_v], -1)


def slab(mesh, G, outward, thick, mat_face, mat_rim, tile=(TILE_MOLLE, TILE_MOLLE)):
    """Closed padded panel from an outer surface grid G (nu, nv, 3). `outward` = the side G's normals should face."""
    nu, nv, _ = G.shape
    N = grid_normals(G)
    if (N.reshape(-1, 3) @ outward).mean() < 0:
        N = -N; flip = True
    else:
        flip = False
    UV = arclen_uv(G, *tile)
    mesh.add(G, N, UV, grid_faces(nu, nv, flip), mat_face)
    I = G - N * thick
    mesh.add(I, -N, UV, grid_faces(nu, nv, not flip), mat_rim)
    # rim around the boundary
    ring = [(i, 0) for i in range(nu)] + [(nu - 1, j) for j in range(1, nv)] + [(i, nv - 1) for i in range(nu - 2, -1, -1)] + [(0, j) for j in range(nv - 2, 0, -1)]
    o = np.array([G[i, j] for i, j in ring]); n_in = np.array([I[i, j] for i, j in ring])
    k = len(ring)
    R = np.stack([o, n_in], 1)                      # (k, 2, 3)
    R = np.concatenate([R, R[:1]], 0)
    c = G.reshape(-1, 3).mean(0)
    rn = R[:, 0] - c; rn -= (rn @ outward)[:, None] * outward; rn /= np.maximum(np.linalg.norm(rn, axis=1, keepdims=True), 1e-9)
    Nr = np.repeat(rn[:, None], 2, 1)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(R[:, 0], axis=0), axis=1))])
    UVr = np.stack([np.repeat(s[:, None] / TILE_WEB, 2, 1), np.tile([0.0, 0.25], (k + 1, 1))], -1)
    f = grid_faces(k + 1, 2, flip)
    # pick winding so the rim faces outward
    tri = R.reshape(-1, 3)[f[0]]
    if np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ Nr.reshape(-1, 3)[f[0][0]] < 0:
        f = f[:, ::-1]
    mesh.add(R, Nr, UVr, f, mat_rim)


def rounded_box(mesh, center, axes, half, r, mat, n=7, tile=TILE_CAMO, uv_off=(0, 0)):
    """axes: (3,3) rows = local x (width), y (depth, outward), z (height) unit vectors."""
    center = np.asarray(center, float); axes = np.asarray(axes, float); half = np.asarray(half, float)
    r = min(r, *(half * 0.95))
    inner = half - r
    t = np.linspace(-1, 1, n)
    for ax in range(3):
        for sgn in (-1, 1):
            u_ax, v_ax = [k for k in range(3) if k != ax]
            U, V = np.meshgrid(t, t, indexing="ij")
            s = np.zeros((n, n, 3)); s[..., ax] = sgn; s[..., u_ax] = U; s[..., v_ax] = V
            c = s * half
            ii = np.clip(c, -inner, inner)
            d = c - ii
            ln = np.linalg.norm(d, axis=-1, keepdims=True)
            face_n = np.zeros(3); face_n[ax] = sgn
            nl = np.where(ln > 1e-9, d / np.maximum(ln, 1e-9), face_n)
            pl = ii + nl * r
            P = center + pl @ axes; Nw = nl @ axes
            uvp = np.stack([pl[..., u_ax], pl[..., v_ax]], -1) / tile + np.asarray(uv_off) + ax * 0.31
            f = grid_faces(n, n, flip=(sgn < 0) ^ (ax == 1))
            tri = P.reshape(-1, 3)[f[0]]
            if np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ Nw.reshape(-1, 3)[f[0][0]] < 0:
                f = f[:, ::-1]
            mesh.add(P, Nw, uvp, f, mat)


def ribbon(mesh, path, nrm, width, thick, mat, tile=TILE_WEB):
    """Strap along path (k,3); nrm (k,3) = outward surface normal along it."""
    path = np.asarray(path, float); nrm = np.asarray(nrm, float)
    tg = np.gradient(path, axis=0); tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
    nrm = nrm - (nrm * tg).sum(1, keepdims=True) * tg; nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    side = np.cross(tg, nrm) * (width / 2)
    out = path + nrm * thick
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]) / tile
    k = len(path)
    for (a, b, na, va, vb) in ((out - side, out + side, nrm, 0.0, 1.0),          # top face
                               (path + side, path - side, -nrm, 1.0, 0.0),       # bottom
                               (out + side, path + side, side, 0.0, 0.12),       # edges
                               (path - side, out - side, -side, 0.88, 1.0)):
        G = np.stack([a, b], 1)
        nn = np.repeat((na / np.maximum(np.linalg.norm(na, axis=1, keepdims=True), 1e-9))[:, None], 2, 1)
        uv = np.stack([np.repeat(s[:, None], 2, 1), np.tile([va, vb], (k, 1))], -1)
        f = grid_faces(k, 2)
        tri = G.reshape(-1, 3)[f[0]]
        if np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ nn.reshape(-1, 3)[f[0][0]] < 0:
            f = f[:, ::-1]
        mesh.add(G, nn, uv, f, mat)


def oriented_faces(G, N):
    """grid_faces for G (nu, nv, 3) wound so the triangles face along the vertex normals N."""
    f = grid_faces(G.shape[0], G.shape[1])
    P = G.reshape(-1, 3); Nf = N.reshape(-1, 3)
    t = P[f]
    c = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    if (c * Nf[f].sum(1)).sum() < 0:
        f = f[:, ::-1]
    return f


def orient(N, out):
    out = np.broadcast_to(np.asarray(out, float), N.shape)
    return -N if (N * out).sum() < 0 else N


def edge_profile(d, r):
    """0 at a seam, rising as a quarter ellipse to 1 at distance r from it (padded/stuffed edge)."""
    t = np.clip(d / r, 0, 1)
    return np.sqrt(1 - (1 - t) ** 2)


def grid_edge_dist(G):
    """Arc-length distance of each grid vertex to the nearest boundary, along u and along v."""
    su = np.concatenate([np.zeros((1, G.shape[1])), np.cumsum(np.linalg.norm(np.diff(G, axis=0), axis=-1), 0)], 0)
    sv = np.concatenate([np.zeros((G.shape[0], 1)), np.cumsum(np.linalg.norm(np.diff(G, axis=1), axis=-1), 1)], 1)
    return np.minimum(su, su[-1:] - su), np.minimum(sv, sv[:, -1:] - sv)


def pillow(mesh, B, out, mat_front, mat_back, T=None, r_edge=None, prof=None, pipe=0.0, pipe_mat="gear_webbing",
           tile=(TILE_CAMO, TILE_CAMO), back_tile=None, uv_front=None):
    """Stuffed/padded panel: back face = base grid B (nu, nv, 3) lying on whatever it rests on, front face pushed
    out along the normal by T, rounding down to the seam where both faces meet (shared boundary, watertight).
    prof (nu, nv) overrides the thickness field. pipe > 0 adds piping along the seam. Returns (front grid, normals)."""
    N = orient(grid_normals(B), out)
    if prof is None:
        du, dv = grid_edge_dist(B)
        prof = np.asarray(T, float) * edge_profile(du, r_edge) * edge_profile(dv, r_edge)
    F = B + N * prof[..., None]
    NF = orient(grid_normals(F), out)
    # at the seam the front normal should point sideways/outward, not back into the panel
    mesh.add(F, NF, arclen_uv(F, *tile) if uv_front is None else uv_front(F), oriented_faces(F, NF), mat_front)
    mesh.add(B, -N, arclen_uv(B, *(back_tile or tile)), oriented_faces(B, -N), mat_back)
    if pipe:
        nu, nv = B.shape[:2]
        ring = [(i, 0) for i in range(nu)] + [(nu - 1, j) for j in range(1, nv)] + \
               [(i, nv - 1) for i in range(nu - 2, -1, -1)] + [(0, j) for j in range(nv - 2, 0, -1)]
        p = np.array([B[i, j] + N[i, j] * pipe * 0.6 for i, j in ring])
        tube(mesh, p, pipe, pipe_mat, closed=True)
    return F, NF


def tube(mesh, path, radius, mat, n=6, closed=False, tile=TILE_WEB):
    """Round cord along a path (piping, zipper tape, bungee)."""
    path = np.asarray(path, float)
    if closed:
        path = np.concatenate([path, path[:1]])
    tg = np.gradient(path, axis=0)
    if closed:
        tg[0] = tg[-1] = path[1] - path[-2]
    tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
    ref = np.array([0, 0, 1.0]) if abs(tg[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    b = np.cross(tg[0], ref); b /= np.linalg.norm(b)
    B = [b]
    for t in tg[1:]:                                   # parallel transport (no twisting)
        b = B[-1] - (B[-1] @ t) * t
        b /= max(np.linalg.norm(b), 1e-9); B.append(b)
    B = np.array(B); Nn = np.cross(B, tg)
    a = np.linspace(0, 2 * np.pi, n + 1)
    dirs = np.cos(a)[None, :, None] * Nn[:, None] + np.sin(a)[None, :, None] * B[:, None]
    G = path[:, None] + radius * dirs
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]) / tile
    uv = np.stack([np.repeat(s[:, None], n + 1, 1), np.tile(np.linspace(0, 1, n + 1), (len(path), 1))], -1)
    mesh.add(G, dirs, uv, oriented_faces(G, dirs), mat)


def strap_pad(mesh, path, nrm, width, T, mat_front, mat_back, r_edge=0.25, curl=0.12, nu=9, pipe=0.07):
    """Padded strap (shoulder pad): a pillow strip along `path` (k,3) lying on the surface whose normal is `nrm`;
    its edges curl down toward the body by `curl` so it drapes over a rounded shoulder."""
    path = np.asarray(path, float); nrm = np.asarray(nrm, float)
    tg = np.gradient(path, axis=0); tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
    nrm = nrm - (nrm * tg).sum(1, keepdims=True) * tg; nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    side = np.cross(tg, nrm)
    u = clustered(nu)
    B = path[None] + side[None] * (u[:, None, None] * width / 2) - nrm[None] * (curl * u[:, None, None] ** 2)
    return pillow(mesh, B, np.repeat(nrm[None], nu, 0), mat_front, mat_back, T=T, r_edge=r_edge, pipe=pipe)


def frame_at(point, normal, up=(0, 0, 1)):
    """(3,3) axes rows: x along surface (horizontal), y = outward normal, z = up along surface."""
    n = np.asarray(normal, float); n /= np.linalg.norm(n)
    z = np.asarray(up, float) - n * (n @ up); z /= np.linalg.norm(z)
    x = np.cross(z, n)
    return np.stack([x, n, z])


def pouch(mesh, base, normal, w, h, d, flap=True, up=(0, 0, 1), tilt=0.0, mat="gear_camo"):
    """A soft pouch sitting on a surface at `base` (centre of its back face)."""
    A = frame_at(base, normal, up)
    if tilt:
        c, s = np.cos(tilt), np.sin(tilt)
        A = np.stack([A[0] * c + A[2] * s, A[1], -A[0] * s + A[2] * c])
    ctr = base + A[1] * (d / 2)
    rounded_box(mesh, ctr, A, (w / 2, d / 2, h / 2), min(0.35, d * 0.35), mat)
    if flap:
        fh = h * 0.32
        rounded_box(mesh, ctr + A[2] * (h / 2 - fh / 2 + 0.05) + A[1] * 0.06, A, (w / 2 + 0.06, d / 2 + 0.04, fh / 2), 0.18, mat, n=5, uv_off=(0.4, 0.2))
        tab = ctr + A[2] * (h / 2 - fh - 0.05) + A[1] * (d / 2 + 0.08)
        rounded_box(mesh, tab, A, (w * 0.14, 0.06, 0.3), 0.04, "gear_hardware", n=3)
    return A


# ======================================================================= pieces
def build_belt(body):
    if "belt" in body.cache:
        return body.cache["belt"]
    m = Mesh()
    # the ring is the belt pulled taut round the current waist: convex hull of the body's cross-sections over the
    # belt's height. (It used to be traced from the original model's stock belt, which bulged ~9 units out
    # behind the lower back and left a big gap there.)
    V0 = body.tris.reshape(-1, 3)
    sel = (V0[:, 2] > 44.0) & (V0[:, 2] < 49.5) & (np.abs(V0[:, 0]) < 7.3)
    q = V0[sel][:, :2] - TORSO_C
    nb = 72
    bc = (np.arange(nb) + 0.5) / nb * 2 * np.pi - np.pi            # bin centres, theta = atan2(x, -y)
    H = convex_hull_2d(np.stack([q[:, 0], -q[:, 1]], 1))           # (sin, cos) frame so ray angle = pi/2 - theta
    prof = ray_to_hull(H, np.pi / 2 - bc)

    def ring_r(theta):
        x = (np.mod(theta + np.pi, 2 * np.pi)) / (2 * np.pi) * nb - 0.5
        x0 = np.floor(x).astype(int)
        a = x - x0
        return prof[x0 % nb] * (1 - a) + prof[(x0 + 1) % nb] * a

    def ring_pt(theta, z, off):
        rr = ring_r(theta) + off
        return np.stack([TORSO_C[0] + rr * np.sin(theta), TORSO_C[1] - rr * np.cos(theta), np.broadcast_to(z, np.shape(theta))], -1)

    def ring_n(theta):
        return np.stack([np.sin(theta), -np.cos(theta), np.zeros_like(theta)], -1)

    th = np.linspace(-np.pi, np.pi, 97)
    zs = np.linspace(44.3, 49.6, 7)
    TH, Z = np.meshgrid(th, zs, indexing="ij")
    G = ring_pt(TH, Z, 0.35)
    # padded battle belt: outer molle face + inner + top/bottom edges (closed ring, so no side rims)
    N = ring_n(TH)
    UV = arclen_uv(G, TILE_MOLLE, TILE_MOLLE)
    m.add(G, N, UV, grid_faces(*TH.shape, flip=False), "gear_molle")
    Gi = ring_pt(TH, Z, -0.05)
    m.add(Gi, -N, UV, grid_faces(*TH.shape, flip=True), "gear_webbing")
    for zi, sgn in ((0, -1), (-1, 1)):
        E = np.stack([G[:, zi], Gi[:, zi]], 1)
        En = np.zeros_like(E); En[..., 2] = sgn
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(E[:, 0], axis=0), axis=1))]) / TILE_WEB
        uv = np.stack([np.repeat(s[:, None], 2, 1), np.tile([0, 0.2], (len(th), 1))], -1)
        f = grid_faces(len(th), 2)
        tri = E.reshape(-1, 3)[f[0]]
        if np.cross(tri[1] - tri[0], tri[2] - tri[0])[2] * sgn < 0:
            f = f[:, ::-1]
        m.add(E, En, uv, f, "gear_webbing")
    # rigger's belt (webbing) around the middle, proud of the pad
    path = ring_pt(th, np.full_like(th, 46.95), 0.36)
    ribbon(m, path, ring_n(th), 1.5, 0.14, "gear_webbing")
    # cobra-style buckle, front centre
    front = ring_pt(np.array(0.0), np.array(46.95), 0.52); fn = ring_n(np.array(0.0))
    A = frame_at(front, fn)
    rounded_box(m, front + A[1] * 0.2, A, (1.25, 0.2, 0.85), 0.12, "gear_hardware", n=5)
    rounded_box(m, front + A[1] * 0.42, A, (0.55, 0.08, 0.55), 0.06, "gear_hardware", n=3)

    rigid = []
    def add_pouch(theta, z, w, h, d, flap=True):
        b = ring_pt(np.array(theta), np.array(z), 0.36)
        n0 = len(np.concatenate(m.P)) if m.P else 0
        pouch(m, b, ring_n(np.array(theta)), w, h, d, flap)
        rigid.append((n0, m.n, b))
    for s in (-1, 1):
        add_pouch(s * 0.62, 46.3, 2.5, 3.4, 1.15)        # mag pouches either side of the buckle
        add_pouch(s * 1.32, 46.2, 2.5, 3.0, 1.5)         # utility pouches on the hips
        add_pouch(s * 2.25, 46.4, 2.1, 2.5, 1.2)         # small pouches toward the back
    body.cache["belt"] = (m, rigid, ["ValveBiped.Bip01_Pelvis", "ValveBiped.Bip01_Spine", "ValveBiped.Bip01_Spine1"])
    return body.cache["belt"]


# ======================================================================= plate carrier
VEST_T = 0.8                     # plate bag thickness


class Plate:
    """Rigid single-curve plate (SAPI-style shooter's cut) standing just clear of the body.
    side = -1: front (the model faces -y), +1: back. Surface: side*y = a + b(z - zm) - c(x) - cv(z)."""

    def __init__(self, body, side, z0, z1, hw, top_hw, cut_v=0.6, Rc=9.0, cv=0.3, clr=0.22, follow=None):
        """follow=R: instead of a straight (tilted) plate, the bag follows the body's vertical profile, with
        concave corners rounded to radius R (the back armour has a thick upper-back shell with a step below it;
        a straight panel resting on the shell would hang far off the lower back)."""
        self.side, self.z0, self.z1, self.hw, self.top_hw, self.cut_v, self.Rc, self.cv = side, z0, z1, hw, top_hw, cut_v, Rc, cv
        self.zm, self.hh = (z0 + z1) / 2, (z1 - z0) / 2
        self.follow = follow
        Q = body.tris.reshape(-1, 3)
        Q = Q[(np.abs(Q[:, 0]) < hw + 0.4) & (Q[:, 2] > z0 - 0.4) & (Q[:, 2] < z1 + 0.4) & (side * (Q[:, 1] - 0.5) > 0)]
        if follow:
            self.cv = 0.0
            e = side * Q[:, 1] + self._c(Q[:, 0])
            step = 0.1
            zg = np.arange(z0 - 1.0, z1 + 1.0 + 1e-6, step)
            ez = np.full(len(zg), np.nan)
            for i, z in enumerate(zg):
                m = np.abs(Q[:, 2] - z) < 0.2
                if m.any():
                    ez[i] = e[m].max()
            ok = np.isfinite(ez)
            ez = np.interp(zg, zg[ok], ez[ok])
            # morphological closing with a disc of radius R (rolling ball from outside): follows the profile but
            # rounds concave corners, never dips below it
            k = int(follow / step)
            off = np.arange(-k, k + 1) * step
            cap = np.sqrt(np.maximum(follow ** 2 - off ** 2, 0))
            P = np.pad(ez, k, mode="edge")
            dil = np.array([(P[i:i + 2 * k + 1] + cap).max() for i in range(len(ez))])
            P = np.pad(dil, k, mode="edge")
            clo = np.array([(P[i:i + 2 * k + 1] - cap).min() for i in range(len(ez))])
            g = np.exp(-0.5 * (np.arange(-6, 7) / 2.5) ** 2); g /= g.sum()
            sm = np.convolve(np.pad(clo, 6, mode="edge"), g, "valid")
            self.zg, self.ag = zg, np.maximum(sm, clo) + clr
            self.b = 0.0; self.a = 0.0
            return
        e = side * Q[:, 1] + self._c(Q[:, 0]) + self._cv(Q[:, 2])
        zz, mx = [], []
        for z in np.linspace(z0, z1, 12):                 # lean of the plate follows the chest/back profile
            m = np.abs(Q[:, 2] - z) < 0.6
            if m.any():
                zz.append(z - self.zm); mx.append(e[m].max())
        self.b = float(np.clip(np.polyfit(zz, mx, 1)[0], -0.3, 0.3))
        self.a = float((e - self.b * (Q[:, 2] - self.zm)).max() + clr)

    def _c(self, x):
        return self.Rc - np.sqrt(np.maximum(self.Rc ** 2 - np.asarray(x) ** 2, 0))

    def _cv(self, z):
        return self.cv * ((np.asarray(z) - self.zm) / self.hh) ** 2

    def y(self, x, z):
        if self.follow:
            return self.side * (np.interp(np.asarray(z, float), self.zg, self.ag) - self._c(x))
        return self.side * (self.a + self.b * (np.asarray(z) - self.zm) - self._c(x) - self._cv(z))

    def half_w(self, v):
        t = np.clip((np.asarray(v) - self.cut_v) / (1 - self.cut_v), 0, 1)
        return self.hw - (self.hw - self.top_hw) * t

    def at(self, x, z, off=0.0):
        """Point on the plate's inner face (+ off along its outward normal) and that normal."""
        x = np.asarray(x, float); z = np.asarray(z, float); e = 1e-3
        fx = (self.y(x + e, z) - self.y(x - e, z)) / (2 * e)
        fz = (self.y(x, z + e) - self.y(x, z - e)) / (2 * e)
        n = np.stack([-fx, np.ones_like(fx), -fz], -1) * self.side
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        p = np.stack([x, self.y(x, z), z], -1)
        return p + n * np.asarray(off)[..., None], n

    def grid(self, nu=29, nv=27):
        U, V = np.meshgrid(clustered(nu), (clustered(nv) + 1) / 2, indexing="ij")
        return self.at(U * self.half_w(V), self.z0 + V * (self.z1 - self.z0))[0]


def tris_of(mesh):
    P, _, _, F, _ = mesh.arrays()
    return P[F]


def sagittal_strap(pts, x0, halfw, start, end, off, zmin, n=56):
    """Path of a strap pulled taut over the shoulder at x = x0: the upper chain of the convex hull of everything
    under it, seen from the side (y, z), from `start` (y, z) over the top to `end`. Returns points + normals."""
    sel = (np.abs(pts[:, 0] - x0) < halfw) & (pts[:, 2] > zmin)
    Q = np.concatenate([pts[sel][:, 1:3], [start, end]])
    ch = resample(hull_chain(Q, np.asarray(start), np.asarray(end), (0.0, 1.0)), n)
    ch = smooth_path(ch, 2)
    t = np.gradient(ch, axis=0)
    n2 = np.stack([t[:, 1], -t[:, 0]], 1); n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-9)
    if ((ch - Q.mean(0)) * n2).sum() < 0:
        n2 = -n2
    ch = ch + n2 * off
    P = np.stack([np.full(n, float(x0)), ch[:, 0], ch[:, 1]], 1)
    N = np.stack([np.zeros(n), n2[:, 0], n2[:, 1]], 1)
    return P, N


def torso_sel(body):
    return (np.abs(body.cent[:, 0]) < 8.0) & (body.cent[:, 2] > 43) & (body.cent[:, 2] < 63)


def cached(body, name, fn):
    if name not in body.cache:
        body.cache[name] = fn(body)
    return body.cache[name]


def vest_parts(body):
    m = Mesh(); rigid = []
    front = Plate(body, -1, 49.6, 59.2, 4.7, 4.15)
    back = Plate(body, 1, 49.6, 59.6, 4.6, 4.15, follow=3.0)
    plate_tris = []
    for pl in (front, back):                           # plate bags: padded, rounded seams, piping, MOLLE face
        B = pl.grid()
        n0 = m.n
        pillow(m, B, (0, pl.side, 0), "gear_ocp_molle", "gear_webbing", T=VEST_T, r_edge=0.42, pipe=0.08,
               tile=(TILE_MOLLE, TILE_MOLLE))
        rigid.append((n0, m.n, B[B.shape[0] // 2, B.shape[1] // 2]))
        plate_tris.append(B.reshape(-1, 3)[grid_faces(*B.shape[:2])])
    plate_tris = np.concatenate(plate_tris)

    # cummerbund: elastic band pulled taut around the torso from under the front plate bag to under the back one.
    # It rests on the convex hull of body + plate bags, so it bridges the dents in the armour and runs straight
    # off the plate edges onto the ribs instead of hugging every contour.
    zc0, zc1 = 49.9, 55.5
    T = body.radial((TORSO_C[0], TORSO_C[1], 0), (0, 0, 1), (0, -1, 0), 43, 63, torso_sel(body),
                    extra=plate_tris).wrapped(band=(zc0, zc1))
    zmid = (zc0 + zc1) / 2
    for s in (-1, 1):
        xf, xb = s * (front.hw - 1.0), s * (back.hw - 1.0)
        thf = T.theta_of([xf, float(front.y(xf, zmid)), zmid])
        thb = T.theta_of([xb, float(back.y(xb, zmid)), zmid])
        TH, Z = np.meshgrid(thf + (thb - thf) * (clustered(49) + 1) / 2, zc0 + (zc1 - zc0) * (clustered(13) + 1) / 2, indexing="ij")
        G = T.point(TH, Z, 0.07, smooth=1)
        out = np.stack([G[..., 0] - TORSO_C[0], G[..., 1] - TORSO_C[1], np.zeros(TH.shape)], -1)
        pillow(m, G, out, "gear_ocp_molle", "gear_webbing", T=0.36, r_edge=0.2, pipe=0.06, tile=(TILE_MOLLE, TILE_MOLLE))

    # padded shoulder straps, taut over the shoulders from the top of the front plate bag to the back one
    pts = np.concatenate([body.tris.reshape(-1, 3), m.arrays()[0]])
    for s in (-1, 1):
        x0 = s * 3.5                                   # on the trapezius, clear of the neck (x < 2.9)
        zf, zb = front.z1 - 1.2, back.z1 - 1.2
        pf = front.at(x0, zf, VEST_T)[0]; pb = back.at(x0, zb, VEST_T)[0]
        P, N = sagittal_strap(pts, x0, 0.6, (pf[1], zf), (pb[1], zb), 0.06, min(zf, zb) - 0.5)
        strap_pad(m, P, N, 1.7, 0.36, "gear_ocp_molle", "gear_webbing", r_edge=0.2, curl=0.1)

    # pouches on the front plate bag: three rifle-mag pouches low, an admin pouch high
    for xs in (-3.0, 0.0, 3.0):
        p, n = front.at(xs, 52.3, VEST_T - 0.06)
        n0 = m.n
        pouch(m, p, n, 2.85, 3.9, 1.25, mat="gear_ocp")
        rigid.append((n0, m.n, p))
    p, n = front.at(0.0, 56.4, VEST_T - 0.06)
    n0 = m.n
    pouch(m, p, n, 3.4, 2.0, 0.6, flap=False, mat="gear_ocp")
    A = frame_at(p, n)
    rounded_box(m, p + A[1] * 0.64 + A[2] * 0.6, A, (1.5, 0.05, 0.12), 0.04, "gear_hardware", n=3)
    rigid.append((n0, m.n, p))
    return m, rigid, front, back


def build_vest(body):
    m, rigid, _, _ = cached(body, "vest", vest_parts)
    return m, rigid, ["ValveBiped.Bip01_Spine1", "ValveBiped.Bip01_Spine2", "ValveBiped.Bip01_Spine4"]


def thigh_map(body, s):
    leg = (np.sign(body.cent[:, 0]) == s) & (np.abs(body.cent[:, 0]) > 0.8) & (np.abs(body.cent[:, 0]) < 9.0) & (np.abs(body.cent[:, 1]) < 7.0) & (body.cent[:, 2] > 22) & (body.cent[:, 2] < 40)
    c = body.cent[leg]
    cx, cy = np.median(c[:, 0]), np.median(c[:, 1])
    return body.radial((cx, cy, 0), (0, 0, 1), (0, -1, 0), 22, 40, leg), np.array([cx, cy])


def build_holster(body):
    """Right thigh (-x): drop-leg platform with a pistol holster, two leg straps, hanger from the belt."""
    m = Mesh()
    T, c = thigh_map(body, -1)
    rigid = []
    for z in (33.6, 29.4):
        th = np.linspace(-np.pi, np.pi, 73)
        path = T.point(th, np.full_like(th, z), 0.12, smooth=1.5)
        nrm = path - np.array([c[0], c[1], z])
        ribbon(m, path, nrm, 1.0, 0.16, "gear_webbing")
    side = -np.pi / 2 - 0.15                                   # outer side of the right thigh, a touch forward
    b = T.point(np.array(side), np.array(31.8), 0.3, smooth=1.5)
    n = np.array([np.sin(side), -np.cos(side), 0])
    n0 = m.n
    A = frame_at(b, n)
    rounded_box(m, b + A[1] * 0.25, A, (1.35, 0.25, 3.0), 0.2, "gear_ocp", n=6)        # platform
    pouch(m, b + A[1] * 0.5 + A[2] * -0.2, n, 1.9, 4.6, 1.35, flap=True, tilt=0.12, mat="gear_ocp")    # holster body
    rounded_box(m, b + A[1] * 1.45 + A[2] * 2.35 + A[0] * 0.3, A, (0.75, 0.55, 0.6), 0.25, "gear_hardware", n=5)  # grip
    rigid.append((n0, m.n, b))
    # hanger strap from the belt down to the platform
    top = b + A[2] * 3.0
    path = np.array([top + (np.array([b[0] - 0.4, b[1], 44.6]) - top) * t for t in np.linspace(0, 1, 6)])
    ribbon(m, path, np.repeat(n[None], len(path), 0), 1.4, 0.18, "gear_webbing")
    return m, rigid, ["ValveBiped.Bip01_R_Thigh"]


def build_thigh_pouch(body):
    """Left thigh (+x): utility drop pouch on the front-outer side, one leg strap, hanger from the belt."""
    m = Mesh()
    T, c = thigh_map(body, 1)
    rigid = []
    z = 32.2
    th = np.linspace(-np.pi, np.pi, 73)
    path = T.point(th, np.full_like(th, z), 0.12, smooth=1.5)
    ribbon(m, path, path - np.array([c[0], c[1], z]), 1.0, 0.16, "gear_webbing")
    side = 0.95
    b = T.point(np.array(side), np.array(33.4), 0.28, smooth=1.5)
    n = np.array([np.sin(side), -np.cos(side), 0])
    n0 = m.n
    pouch(m, b, n, 2.9, 3.7, 1.45, mat="gear_ocp")
    rigid.append((n0, m.n, b))
    A = frame_at(b, n)
    top = b + A[2] * 1.85
    path = np.array([top + (np.array([top[0] + 0.3, top[1], 44.6]) - top) * t for t in np.linspace(0, 1, 6)])
    ribbon(m, path, np.repeat(n[None], len(path), 0), 1.2, 0.18, "gear_webbing")
    return m, rigid, ["ValveBiped.Bip01_L_Thigh"]


def build_backpack(body):
    """Assault pack worn over the plate carrier: contoured back panel resting on the back plate bag, stuffed
    clamshell body (fullest low down), front admin pocket, compression straps, padded S-curve shoulder straps
    pulled taut over the shoulders, lower adjuster straps round the ribs, sternum strap."""
    vm, _, front, back = cached(body, "vest", vest_parts)
    bm = cached(body, "belt", build_belt)[0]
    vt, bt = tris_of(vm), tris_of(bm)
    m = Mesh()

    # ---- back panel surface: rear depth map of body + vest + belt, bridged (a stiff padded panel spans dents)
    X0, X1, Z0, Z1, RES = -5.8, 5.8, 43.0, 62.0, 0.1
    D = back_depth(np.concatenate([body.tris, vt, bt]), X0, X1, Z0, Z1, RES)
    D[~np.isfinite(D)] = np.nanmin(D)
    M = D.copy()
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            if dx * dx + dy * dy <= 16:
                M = np.maximum(M, np.roll(np.roll(D, dy, 0), dx, 1))
    hw0, zp0, zp1 = 4.6, 46.0, 59.3
    Hp = zp1 - zp0
    zrow = Z1 - (np.arange(M.shape[0]) + 0.5) * RES; xcol = X0 + (np.arange(M.shape[1]) + 0.5) * RES
    rr = np.where((zrow > zp0 - 0.6) & (zrow < zp1 + 0.6))[0]; cc = np.where(np.abs(xcol) < hw0 + 0.6)[0]
    # semi-rigid padded panel: partly bridges dents (envelope) but the straps/weight pull it in against the vest
    STIFF = 0.3
    for c in cc:
        M[rr, c] += STIFF * (upper_envelope(zrow[rr], M[rr, c]) - M[rr, c])
    for r in rr:
        M[r, cc] += STIFF * (upper_envelope(xcol[cc], M[r, cc]) - M[r, cc])
    k = np.arange(-9, 10); g = np.exp(-0.5 * (k / 3.0) ** 2); g /= g.sum()
    Pm = np.pad(M, 9, mode="edge")
    Pm = sum(w * Pm[:, 9 + o: 9 + o + M.shape[1]] for o, w in zip(k, g))
    M = sum(w * Pm[9 + o: 9 + o + M.shape[0]] for o, w in zip(k, g)) + 0.14

    def by(x, z):
        fx = (np.asarray(x) - X0) / RES - 0.5; fz = (Z1 - np.asarray(z)) / RES - 0.5
        x0 = np.clip(np.floor(fx).astype(int), 0, M.shape[1] - 2); z0 = np.clip(np.floor(fz).astype(int), 0, M.shape[0] - 2)
        ax = np.clip(fx - x0, 0, 1); az = np.clip(fz - z0, 0, 1)
        return (M[z0, x0] * (1 - ax) * (1 - az) + M[z0, x0 + 1] * ax * (1 - az) + M[z0 + 1, x0] * (1 - ax) * az + M[z0 + 1, x0 + 1] * ax * az)

    def hw(v):
        return hw0 * (1 - 0.07 * np.asarray(v))           # slight taper toward the top

    def base(u, v):
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        x = u * hw(v); z = zp0 + v * Hp
        return np.stack([x, by(x, z), z], -1)

    def snormal(fn, u, v, e=2e-3):
        u = np.asarray(u, float); v = np.asarray(v, float)
        n = -np.cross(fn(u + e, v) - fn(u - e, v), fn(u, v + e) - fn(u, v - e))
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)

    def prof(u, v):
        u = np.asarray(u, float); v = np.asarray(v, float)
        thick = (2.4 + 1.5 * np.exp(-((v - 0.38) / 0.42) ** 2)) * (1 - 0.1 * u * u)   # fullest low in the bag
        du = np.clip(1 - np.abs(u), 0, None) * hw(v); dv = np.clip(np.minimum(v, 1 - v), 0, None) * Hp
        return thick * edge_profile(du, 1.25) * edge_profile(dv, 1.0)

    def front0(u, v):
        return base(u, v) + snormal(base, u, v) * prof(u, v)[..., None]

    def front(u, v, off=0.0):
        p = front0(u, v)
        return p + snormal(front0, u, v) * off if off else p

    n_rigid0 = m.n
    U, V = np.meshgrid(clustered(39), (clustered(45) + 1) / 2, indexing="ij")
    def wrap_uv(F):                                    # unwrap round the side walls: no stretching on the gussets
        ymax = F[..., 1].max(1, keepdims=True)
        u = F[..., 0] + np.sign(U) * (ymax - F[..., 1])
        return np.stack([u / TILE_CAMO, F[..., 2] / TILE_CAMO], -1)
    pillow(m, base(U, V), (0, 1.0, 0), "gear_camo", "gear_webbing", prof=prof(U, V), pipe=0.09, uv_front=wrap_uv)

    # clamshell zipper running round the bag's shoulder, two pulls at the top
    phi = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    su = np.sign(np.cos(phi)) * np.abs(np.cos(phi)) ** 0.25; sv = np.sign(np.sin(phi)) * np.abs(np.sin(phi)) ** 0.25
    vv = 0.5 + sv * (0.5 - 0.6 / Hp); uu = su * (1 - 0.6 / hw(vv))
    tube(m, front(uu, vv, 0.01), 0.06, "gear_hardware", closed=True)
    for us in (-0.22, 0.18):
        vz = 1 - 0.6 / Hp
        p = front(us, vz, 0.05); n = snormal(front0, us, vz)
        A = frame_at(p, n)
        rounded_box(m, p - A[2] * 0.3, A, (0.12, 0.05, 0.3), 0.04, "gear_hardware", n=3)

    # front admin pocket (stuffed, MOLLE face, zipped top)
    U2, V2 = np.meshgrid(0.66 * clustered(25), 0.07 + 0.43 * (clustered(21) + 1) / 2, indexing="ij")
    F2, N2 = pillow(m, front(U2, V2, 0.02), snormal(front0, U2, V2), "gear_molle", "gear_camo", T=1.05, r_edge=0.5,
                    pipe=0.07, tile=(TILE_MOLLE, TILE_MOLLE))
    tube(m, F2[3:-3, -5] + N2[3:-3, -5] * 0.03, 0.05, "gear_hardware")

    # compression straps across the bag above the pocket, wrapping the side walls, with ladder-lock buckles
    for vz in (0.64, 0.86):
        u = np.linspace(-1, 1, 81)
        ribbon(m, front(u, vz, 0.02), snormal(front0, u, vz), 0.7, 0.1, "gear_webbing")
        for us in (-0.55, 0.55):
            p = front(us, vz, 0.13); A = frame_at(p, snormal(front0, us, vz))
            rounded_box(m, p, A, (0.42, 0.08, 0.42), 0.06, "gear_hardware", n=4)

    # grab handle on top
    a, b = front(-0.18, 0.975, 0.0), front(0.18, 0.975, 0.0)
    t = np.linspace(0, 1, 14)[:, None]
    mid = (a + b) / 2 + np.array([0, 0.2, 0.7])
    hp = (1 - t) ** 2 * a + 2 * t * (1 - t) * mid + t ** 2 * b
    ribbon(m, hp, np.repeat([[0, 0.3, 1.0]], len(hp), 0), 0.9, 0.12, "gear_webbing")
    rigid = [(n_rigid0, m.n, base(0.0, 0.5))]

    # ---- padded S-curve shoulder straps, taut over the vest's shoulders, from the pack top to mid-chest
    pts = np.concatenate([body.tris.reshape(-1, 3), vm.arrays()[0]])
    pad_paths = []
    pad_mesh = Mesh()
    for s in (-1, 1):
        x0 = s * 3.7
        zf, zb = 55.2, zp1 - 1.3
        band = pts[(np.abs(pts[:, 0] - x0) < 0.75) & (np.abs(pts[:, 2] - zf) < 0.3) & (pts[:, 1] < TORSO_C[1])]
        P, N = sagittal_strap(pts, x0, 0.75, (band[:, 1].min(), zf), (float(by(x0, zb)), zb), 0.1, zf - 0.5)
        w = smoothstep((58.5 - P[:, 2]) / 3.5) * (P[:, 1] < TORSO_C[1])
        P[:, 0] += s * 0.35 * w                                   # strap swings outward down the chest
        P = smooth_path(P, 2)
        for mesh in (m, pad_mesh):
            strap_pad(mesh, P, N, 2.0, 0.5, "gear_black", "gear_webbing", r_edge=0.28, curl=0.14)
        pad_paths.append(P)

    # torso surface including vest, belt and the pads (for straps that wrap round over all of it)
    Tw = body.radial((TORSO_C[0], TORSO_C[1], 0), (0, 0, 1), (0, -1, 0), 43, 63, torso_sel(body),
                     extra=np.concatenate([vt, bt, tris_of(pad_mesh)])).wrapped()
    for s, P in zip((-1, 1), pad_paths):
        # lower adjuster strap: from the pad's end round under the arm to the bag's bottom corner
        th0 = Tw.theta_of(P[0]); z0 = P[0, 2] + 0.4
        corner = front(s * 0.995, 0.12)            # into the side seam, next to the back panel
        th1 = Tw.theta_of(corner); z1 = corner[2]
        t = np.linspace(0, 1, 34)
        th = th0 + (th1 - th0) * t ** 0.85; zz = z0 + (z1 - z0) * t ** 1.7
        path = Tw.point(th, zz, 0.06, smooth=1)
        bl = smoothstep((t - 0.7) / 0.3)[:, None]           # last stretch runs straight into the bag's corner
        path = path * (1 - bl) + corner * bl
        axis_pts = np.stack([np.full_like(zz, TORSO_C[0]), np.full_like(zz, TORSO_C[1]), zz], 1)
        ribbon(m, path, path - axis_pts, 0.85, 0.12, "gear_webbing")
        p = Tw.point(np.array(th0 + (th1 - th0) * 0.02), np.array(z0), 0.2, smooth=1)
        A = frame_at(p, p - np.array([TORSO_C[0], TORSO_C[1], p[2]]))
        rounded_box(m, p, A, (0.55, 0.1, 0.32), 0.06, "gear_hardware", n=4)

    # sternum strap bridging the two pads, with a side-release buckle
    zs = 57.3
    ths = []
    for P in pad_paths:
        fr = P[P[:, 1] < TORSO_C[1]]
        ths.append(Tw.theta_of(fr[np.argmin(np.abs(fr[:, 2] - zs))]))
    th = np.linspace(ths[0], ths[1], 41)
    path = Tw.point(th, np.full_like(th, zs), 0.04, smooth=1)
    axis_pts = np.stack([np.full_like(th, TORSO_C[0]), np.full_like(th, TORSO_C[1]), np.full_like(th, zs)], 1)
    ribbon(m, path, path - axis_pts, 0.6, 0.1, "gear_webbing")
    p = Tw.point(np.array(0.0), np.array(zs), 0.2, smooth=1)
    A = frame_at(p, [0, -1, 0])
    rounded_box(m, p, A, (0.7, 0.12, 0.36), 0.08, "gear_hardware", n=4)
    # pads and straps are skinned to the torso; only the bag itself is rigid
    return m, rigid, ["ValveBiped.Bip01_Spine2", "ValveBiped.Bip01_Spine4"]


# ======================================================================= output
def weights_for(body, mesh, rigid, allowed):
    P, N, UV, F, mats = mesh.arrays()
    w, b = body.weights_near(P, allowed)
    for n0, n1, pt in rigid:
        rw, rb = body.weights_near(np.asarray(pt)[None], allowed)
        w[n0:n1], b[n0:n1] = rw[0], rb[0]
    return w, b


def write_smd(path, body, mesh, w, b):
    P, N, UV, F, mats = mesh.arrays()
    L = ["version 1", "nodes"]
    for i, bn in enumerate(body.bones):
        L.append(f'{i} "{bn["name"]}" {bn["parent"]}')
    L += ["end", "skeleton", "time 0"]
    for i, bn in enumerate(body.bones):
        p, r = bn["pos"], bn["rot"]
        L.append(f"{i} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {r[0]:.6f} {r[1]:.6f} {r[2]:.6f}")
    L += ["end", "triangles"]
    for t, mat in zip(F, mats):
        L.append(mat)
        for vi in t:
            p, n, uv = P[vi], N[vi], UV[vi]
            links = [(int(b[vi, k]), float(w[vi, k])) for k in range(3) if w[vi, k] > 1e-4]
            ls = " ".join(f"{bi} {wi:.4f}" for bi, wi in links)
            L.append(f"{links[0][0]} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {n[0]:.4f} {n[1]:.4f} {n[2]:.4f} "
                     f"{uv[0]:.5f} {1 - uv[1]:.5f} {len(links)} {ls}")
    L.append("end")
    path.write_text("\n".join(L) + "\n")


def write_skeleton_smd(path, body):
    L = ["version 1", "nodes"] + [f'{i} "{bn["name"]}" {bn["parent"]}' for i, bn in enumerate(body.bones)]
    L += ["end", "skeleton", "time 0"]
    for i, bn in enumerate(body.bones):
        p, r = bn["pos"], bn["rot"]
        L.append(f"{i} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {r[0]:.6f} {r[1]:.6f} {r[2]:.6f}")
    L += ["end"]
    path.write_text("\n".join(L) + "\n")


PIECES = [("belt", build_belt), ("vest", build_vest), ("holster", build_holster),
          ("thighpouch", build_thigh_pouch), ("backpack", build_backpack)]


def write_qc(names):
    q = ['$modelname "signalshock/signalshock_gear.mdl"', '$cdmaterials "signalshock\\gear\\"',
         '$surfaceprop "cloth"', '$illumposition 0 0 40', '$ambientboost']
    for n in names:
        q.append(f'$bodygroup "{n}"\n{{\n\tstudio "{n}.smd"\n\tblank\n}}')
    q.append('$sequence "idle" "skeleton.smd" fps 30 loop')
    (BUILD / "gear.qc").write_text("\n".join(q) + "\n")


def compile_model():
    exe = GMOD / "bin/studiomdl.exe"
    game = GMOD / "garrysmod"
    r = subprocess.run([str(exe), "-nop4", "-game", str(game), str(BUILD / "gear.qc")], capture_output=True, text=True)
    log = r.stdout + r.stderr
    (BUILD / "compile.log").write_text(log)
    if "Completed" not in log and r.returncode != 0:
        print(log[-3000:])
        raise SystemExit("studiomdl failed (see tools/gear/build/compile.log)")
    src = game / "models/signalshock"
    dst = ROOT / "addon/models/signalshock"
    moved = []
    for f in src.glob("signalshock_gear.*"):
        shutil.move(str(f), dst / f.name); moved.append(f.name)
    print("compiled:", ", ".join(sorted(moved)))


def main():
    BUILD.mkdir(exist_ok=True)
    body = Body()
    names = []
    for name, fn in PIECES:
        mesh, rigid, allowed = fn(body)
        w, b = weights_for(body, mesh, rigid, allowed)
        write_smd(BUILD / f"{name}.smd", body, mesh, w, b)
        print(f"{name}: {mesh.n} verts, {len(mesh.mats)} tris")
        names.append(name)
    write_skeleton_smd(BUILD / "skeleton.smd", body)
    write_qc(names)
    import gear_textures
    gear_textures.build()
    if "--no-compile" not in sys.argv:
        compile_model()


if __name__ == "__main__":
    main()
