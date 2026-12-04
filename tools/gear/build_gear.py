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
PACK_HARNESS = False          # backpack shoulder straps, lower adjusters and sternum strap (off: just the bag)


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
        self.jiggle = []          # extra bones added by the gear (dangling grenades): dicts like self.bones + length
        self.attachments = []     # QC attachments added by the gear: (name, bone name, local position)

    def all_bones(self):
        return self.bones + self.jiggle

    def add_jiggle_bone(self, name, parent_name, origin, xaxis, zhint, length):
        """New bone at `origin` whose +X points along `xaxis` (a flexible jigglebone's tip direction), child of
        parent_name. Returns its bone index (after the body's bones)."""
        for i, jb in enumerate(self.jiggle):
            if jb["name"] == name:
                return len(self.bones) + i
        x = np.asarray(xaxis, float); x /= np.linalg.norm(x)
        z = np.asarray(zhint, float) - x * (x @ zhint); z /= np.linalg.norm(z)
        W = np.eye(4); W[:3, 0], W[:3, 1], W[:3, 2], W[:3, 3] = x, np.cross(z, x), z, origin
        pi = self.bone_index[parent_name]
        Lm = np.linalg.inv(self.bones[pi]["world"]) @ W
        R = Lm[:3, :3]                                     # Source RadianEuler: R = Rz Ry Rx
        ry = np.arcsin(np.clip(-R[2, 0], -1, 1)); rx = np.arctan2(R[2, 1], R[2, 2]); rz = np.arctan2(R[1, 0], R[0, 0])
        self.jiggle.append(dict(name=name, parent=pi, pos=Lm[:3, 3], rot=np.array([rx, ry, rz]), world=W, length=length))
        return len(self.bones) + len(self.jiggle) - 1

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
        self.chunk_mats = []                           # material of each add() chunk (one per P/N/UV entry)
        self.n = 0

    def add(self, P, N, UV, faces, mat):
        P = np.asarray(P, float).reshape(-1, 3); N = np.asarray(N, float).reshape(-1, 3); UV = np.asarray(UV, float).reshape(-1, 2)
        self.P.append(P); self.N.append(N); self.UV.append(UV)
        self.tris.append(np.asarray(faces, int).reshape(-1, 3) + self.n); self.mats += [mat] * len(faces)
        self.chunk_mats.append(mat)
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


def pouch(mesh, base, normal, w, h, d, flap=True, up=(0, 0, 1), tilt=0.0, mat="gear_ocp"):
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
def thermal_detonator(mesh, c, A, R):
    """Thermal-detonator ball at c (frame A: x across, y outward, z up), radius R: lat/long UV sphere (gear_thermal:
    brushed silver, panel seams; texture seam at the back, toward the bag), a raised ribbed band round the equator
    (gear_thermal_band) and a control panel on the band facing outward (gear_hardware housing + gear_thermal_panel face:
    arming slider, buttons, self-illuminated red lights)."""
    nu, nv = 40, 21
    lon = (np.linspace(0, 1, nu + 1) - 0.5) * 2 * np.pi              # u = 0.5 faces out (A[1]); seam at the back
    ph = np.linspace(0, np.pi, nv)                                   # colatitude from the top
    L, P_ = np.meshgrid(lon, ph, indexing="ij")
    d = (np.sin(P_) * np.cos(L))[..., None] * A[1] + (np.sin(P_) * np.sin(L))[..., None] * A[0] + np.cos(P_)[..., None] * A[2]
    G = c + d * R
    UV = np.stack(np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv), indexing="ij"), -1)
    def add(G, N, UV, mat):
        f = grid_faces(*G.shape[:2])
        k = (G.shape[1] - 1) // 2                                     # orient by a face away from the poles
        tri = G.reshape(-1, 3)[f[k]]
        if np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ N.reshape(-1, 3)[f[k][0]] < 0:
            f = f[:, ::-1]
        mesh.add(G, N, UV, f, mat)
    add(G, d, UV, "gear_thermal")
    # equator band: outer face + top/bottom lips back to the sphere (separate grids: crisp edges)
    hb, Rb = R * 0.17, R * 1.06
    ri = np.sqrt(R ** 2 - hb ** 2) - 0.02
    radial = np.cos(lon)[:, None] * A[1] + np.sin(lon)[:, None] * A[0]           # (nu+1, 3)
    u = np.linspace(0, 8, nu + 1)                                                 # 8 rib tiles round the band
    for rows, nrm in (([(Rb, hb), (Rb, -hb)], radial[:, None, :].repeat(2, 1)),
                      ([(ri, hb), (Rb, hb)], np.repeat(A[2][None, None], nu + 1, 0).repeat(2, 1)),
                      ([(Rb, -hb), (ri, -hb)], np.repeat(-A[2][None, None], nu + 1, 0).repeat(2, 1))):
        Gb = np.stack([c + radial * r + A[2] * z for r, z in rows], 1)
        UVb = np.stack(np.meshgrid(u, [0.0, 1.0], indexing="ij"), -1)
        add(Gb, nrm, UVb, "gear_thermal_band")
    # control panel on the band, facing out
    pw, ph_ = R * 0.4, hb * 1.05
    rounded_box(mesh, c + A[1] * (Rb + 0.03), A, (pw, 0.07, ph_), 0.03, "gear_hardware", n=3)
    X, Z = np.meshgrid(np.linspace(-pw * 0.9, pw * 0.9, 2), np.linspace(ph_ * 0.85, -ph_ * 0.85, 2), indexing="ij")
    Gp = c + A[1] * (Rb + 0.105) + X[..., None] * A[0] + Z[..., None] * A[2]     # u along A[0] = viewer's right
    UVp = np.stack(np.meshgrid([0.0, 1.0], [0.0, 1.0], indexing="ij"), -1)        # v = 0 top (write_smd flips)
    add(Gp, np.repeat(A[1][None, None], 2, 0).repeat(2, 1), UVp, "gear_thermal_panel")


def grenade_hang(mesh, body, name, parent, hook, normal, up=(0, 0, 1)):
    """Grenade with a thermal-detonator ball (thermal_detonator), clipped to a MOLLE row by its spoon, the way they're really carried: the
    grenade sits upright in front of the row (fuze on top); the spoon runs from the fuze down the body's inner side as
    a near-straight lever angling in toward the bag, slides down behind the webbing and its free end pokes out just
    below the row with a slight kick. Everything hangs from a jigglebone pivoting at the row (sways as the wearer
    moves). Returns a rigging entry ("bone", n0, n1, bone_index) for weights_for."""
    A = frame_at(hook, normal, up)
    R = 0.95
    c = hook + A[1] * (R + 0.2) + A[2] * 0.1                    # body centre: in front of the row, a touch above it
    fz = c + A[2] * (R + 0.18)
    n0 = mesh.n
    thermal_detonator(mesh, c, A, R)                                                                 # body
    rounded_box(mesh, fz, A, (0.26, 0.26, 0.24), 0.1, "gear_hardware", n=4)                           # fuze
    # spoon: hinged on the fuze's inner side, over the body's inner shoulder, then straight down into the row
    sh = c + (-A[1] * np.sin(np.radians(42)) + A[2] * np.cos(np.radians(42))) * (R + 0.07)
    pts = np.array([fz - A[1] * 0.18 + A[2] * 0.16,            # hinge lip on the fuze
                    fz - A[1] * 0.34 + A[2] * 0.02,
                    sh,                                         # inner shoulder of the body
                    hook - A[1] * 0.03 + A[2] * 0.32,           # in behind the webbing at the row's top edge
                    hook - A[1] * 0.04 - A[2] * 0.3,            # behind the webbing
                    hook + A[1] * 0.07 - A[2] * 0.62])          # free end, kicked out below the row
    sp = resample(pts, 30)
    sp = smooth_path(sp, 1)
    tg = np.gradient(sp, axis=0); nrm = np.cross(tg, A[0]); nrm *= np.sign((nrm * A[1]).sum(1, keepdims=True) + 1e-9)
    ribbon(mesh, sp, nrm, 0.34, 0.05, "gear_hardware")
    rc = fz + A[0] * 0.5 - A[2] * 0.05                                                                # pin + ring
    rounded_box(mesh, (fz + rc) / 2, A, (0.22, 0.03, 0.03), 0.02, "gear_hardware", n=3)
    t = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    tube(mesh, rc + A[0] * 0.24 + 0.24 * (np.cos(t)[:, None] * A[0] + np.sin(t)[:, None] * A[2]), 0.04,
         "gear_hardware", closed=True)
    bi = body.add_jiggle_bone(name, parent, hook, c - hook, A[2], float(np.linalg.norm(c - hook)))
    return ("bone", n0, mesh.n, bi)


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
    m.add(G, N, UV, grid_faces(*TH.shape, flip=False), "gear_ocp_molle")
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

    def __init__(self, body, side, z0, z1, hw, top_hw, cut_v=0.6, Rc=9.0, cv=0.3, clr=0.22, follow=None, contour=None):
        """follow=R: instead of a straight (tilted) plate, the bag follows the body's vertical profile, with
        concave corners rounded to radius R (the back armour has a thick upper-back shell with a step below it;
        a straight panel resting on the shell would hang far off the lower back).
        contour=R: the bag follows the body in both x and z (depth map closed with a ball of radius R, so it
        bridges dents narrower than that but sits flush on the chest's curvature)."""
        self.side, self.z0, self.z1, self.hw, self.top_hw, self.cut_v, self.Rc, self.cv = side, z0, z1, hw, top_hw, cut_v, Rc, cv
        self.zm, self.hh = (z0 + z1) / 2, (z1 - z0) / 2
        self.follow = follow
        self.contour = contour
        if contour:
            self._fit_contour(body, contour, clr)
            return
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

    def _fit_contour(self, body, R, clr, res=0.1):
        X0, X1 = -self.hw - 1.5, self.hw + 1.5
        Z0, Z1 = self.z0 - 1.5, self.z1 + 1.5
        t = body.tris * np.array([1.0, self.side, 1.0])          # mirror so the plate's side faces +y
        D = back_depth(t, X0, X1, Z0, Z1, res)                    # D = side*y of the outermost surface
        D[~np.isfinite(D)] = np.nanmin(D)
        k = int(R / res)
        off = np.arange(-k, k + 1)
        OZ, OX = np.meshgrid(off, off, indexing="ij")
        r2 = (OZ * res) ** 2 + (OX * res) ** 2
        inside = r2 <= R * R
        cap = np.sqrt(np.maximum(R * R - r2, 0))[inside]
        oz, ox = OZ[inside], OX[inside]
        H, W = D.shape

        def sweep(A, sign):                                      # grey dilation (+) / erosion (-) with the ball
            P = np.pad(A, k, mode="edge")
            out = np.full_like(A, -np.inf if sign > 0 else np.inf)
            for dz, dx, c in zip(oz, ox, cap):
                v = P[k + dz:k + dz + H, k + dx:k + dx + W] + sign * c
                out = np.maximum(out, v) if sign > 0 else np.minimum(out, v)
            return out
        C = sweep(sweep(D, 1), -1)                               # closing: never below the body, rounds dents
        g = np.exp(-0.5 * (np.arange(-6, 7) / 2.5) ** 2); g /= g.sum()
        S = np.pad(C, 6, mode="edge")
        S = sum(w * S[:, 6 + o:6 + o + W] for o, w in zip(range(-6, 7), g))
        S = sum(w * S[6 + o:6 + o + H] for o, w in zip(range(-6, 7), g))
        self.cmap = np.maximum(S, C) + clr
        self.cgrid = (X0, Z1, res)
        self.a = self.b = 0.0

    def _cy(self, x, z):
        X0, Z1, res = self.cgrid
        M = self.cmap
        fx = (np.asarray(x, float) - X0) / res - 0.5; fz = (Z1 - np.asarray(z, float)) / res - 0.5
        x0 = np.clip(np.floor(fx).astype(int), 0, M.shape[1] - 2); z0 = np.clip(np.floor(fz).astype(int), 0, M.shape[0] - 2)
        ax = np.clip(fx - x0, 0, 1); az = np.clip(fz - z0, 0, 1)
        return (M[z0, x0] * (1 - ax) * (1 - az) + M[z0, x0 + 1] * ax * (1 - az) + M[z0 + 1, x0] * (1 - ax) * az + M[z0 + 1, x0 + 1] * ax * az)

    def _c(self, x):
        return self.Rc - np.sqrt(np.maximum(self.Rc ** 2 - np.asarray(x) ** 2, 0))

    def _cv(self, z):
        return self.cv * ((np.asarray(z) - self.zm) / self.hh) ** 2

    def y(self, x, z):
        if self.contour:
            return self.side * self._cy(x, z)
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


def curved_strap(pts, s, xc, halfw, start, end, off, zmin, n=56, lat=0.8):
    """Like sagittal_strap, but the strap's centreline x varies along it: xc(y, z) -> |x| of the centreline (side s).
    The hull is taken in a space sheared so the centreline sits at x' = 0, so the strap still runs taut over
    whatever is under it while fanning in/out (e.g. a pack strap: close-set at the pack, out over the trapezius,
    sweeping toward the armpit on the chest). Normals are tilted sideways to the surface under the strap, found
    from two parallel hull chains `lat` either side, so a flat pad lies on a sloping shoulder instead of on edge."""
    def chain(shift, m):
        xs = s * pts[:, 0] - xc(pts[:, 1], pts[:, 2]) - shift
        sel = (np.abs(xs) < halfw) & (pts[:, 2] > zmin)
        Q = np.concatenate([pts[sel][:, 1:3], [start, end]])
        return Q, resample(hull_chain(Q, np.asarray(start), np.asarray(end), (0.0, 1.0)), m)

    Q, ch = chain(0.0, n)
    ch = smooth_path(ch, 2)
    t = np.gradient(ch, axis=0)
    n2 = np.stack([t[:, 1], -t[:, 0]], 1); n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-9)
    if ((ch - Q.mean(0)) * n2).sum() < 0:
        n2 = -n2

    def height(C):                                   # offset chain's height above each main point, along n2
        d = C[None] - ch[:, None]                                        # (n, m, 2)
        along = (d * n2[:, None]).sum(-1)
        perp = np.abs(d[..., 0] * n2[:, None, 1] - d[..., 1] * n2[:, None, 0])
        return along[np.arange(n), perp.argmin(1)]
    hp, hm = height(chain(lat, 4 * n)[1]), height(chain(-lat, 4 * n)[1])

    ch = ch + n2 * off
    x = s * xc(ch[:, 0], ch[:, 1])
    P = np.stack([x, ch[:, 0], ch[:, 1]], 1)
    N0 = np.stack([np.zeros(n), n2[:, 0], n2[:, 1]], 1)
    tg = np.gradient(P, axis=0); tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
    L = np.array([s, 0.0, 0.0]) * 2 * lat + N0 * np.clip(hp - hm, -1.2 * lat, 1.2 * lat)[:, None]   # +s side minus -s side
    N = s * np.cross(L, tg)
    N *= np.sign((N * N0).sum(1, keepdims=True)) + 1e-12
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    return P, N


def torso_sel(body):
    return (np.abs(body.cent[:, 0]) < 8.0) & (body.cent[:, 2] > 43) & (body.cent[:, 2] < 63)


def cached(body, name, fn):
    if name not in body.cache:
        body.cache[name] = fn(body)
    return body.cache[name]


def vest_parts(body):
    m = Mesh(); rigid = []
    front = Plate(body, -1, 49.6, 59.2, 4.7, 4.15, contour=3.0)
    back = Plate(body, 1, 49.6, 59.6, 4.6, 4.15, follow=3.0)
    plate_tris = []
    bag_anchor = []
    for pl in (front, back):                           # plate bags: padded, rounded seams, piping, MOLLE face
        B = pl.grid()
        n0 = m.n
        pillow(m, B, (0, pl.side, 0), "gear_ocp_molle", "gear_webbing", T=VEST_T, r_edge=0.42, pipe=0.08,
               tile=(TILE_MOLLE, TILE_MOLLE))
        bag_anchor.append(B[B.shape[0] // 2, B.shape[1] // 2])
        rigid.append((n0, m.n, bag_anchor[-1]))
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

    # frag grenades clipped by their spoons to the cummerbund's MOLLE, one each side just behind the front plate bag
    for s in (-1, 1):
        xf, xb = s * (front.hw - 1.0), s * (back.hw - 1.0)
        thf = T.theta_of([xf, float(front.y(xf, zmid)), zmid])
        thb = T.theta_of([xb, float(back.y(xb, zmid)), zmid])
        th = thf + 0.2 * (thb - thf)
        hk = T.point(np.array(th), np.array(zmid - 0.4), 0.07 + 0.36, smooth=1)
        rigid.append(grenade_hang(m, body, f"ss_gren_vest_{'L' if s > 0 else 'R'}", "ValveBiped.Bip01_Spine2", hk,
                                  np.array([hk[0] - TORSO_C[0], hk[1] - TORSO_C[1], 0.0])))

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
        pouch(m, p, n, 2.85, 3.9, 1.25)
        rigid.append((n0, m.n, p))
    p, n = front.at(0.0, 56.4, VEST_T - 0.06)
    n0 = m.n
    pouch(m, p, n, 3.4, 2.0, 0.6, flap=False)
    A = frame_at(p, n)
    rounded_box(m, p + A[1] * 0.64 + A[2] * 0.6, A, (1.5, 0.05, 0.12), 0.04, "gear_hardware", n=3)
    rigid.append((n0, m.n, p))

    # name tapes on the upper chest above the admin pouch: RASCAL on the wearer's right, G.A.R. on the left
    TW, TH, TZ = 2.4, 0.6, 58.25
    for xc, mat in ((-1.35, "gear_tape_rascal"), (1.35, "gear_tape_gar")):
        # the upper chest slopes back steeply: fit the plate-space rectangle so the tape is TW x TH along the
        # bag's outer surface and centred at height TZ there (u runs +x: the model faces -y, so -x is on the viewer's left;
        # v runs top -> bottom: write_smd stores 1 - v, so v = 0 is the top of the image in game)
        hx, hz, zc = TW / 2, TH / 2, TZ
        for _ in range(4):
            X, Z = np.meshgrid(np.linspace(xc - hx, xc + hx, 13), np.linspace(zc + hz, zc - hz, 7), indexing="ij")
            G = front.at(X, Z, VEST_T + 0.07)[0]
            Lu = np.linalg.norm(np.diff(G[:, 3], axis=0), axis=1).sum(); Lv = np.linalg.norm(np.diff(G[6], axis=0), axis=1).sum()
            hx *= TW / Lu; hz *= TH / Lv; zc += TZ - G[6, 3, 2]
        UVt = arclen_uv(G, 1, 1); Lu, Lv = UVt[-1, :, 0].max(), UVt[:, -1, 1].max()     # UVs exactly 0..1
        n0 = m.n
        slab(m, G, np.array([0.0, -1.0, 0.0]), 0.07, mat, "gear_webbing", tile=(Lu, Lv))
        # skinned exactly like the front bag (rigid to its anchor): per-vertex weights let the bag move differently
        # from the tape while breathing and the tape sank into it
        rigid.append((n0, m.n, bag_anchor[0]))
    return m, rigid, front, back


def build_vest(body):
    m, rigid, _, _ = cached(body, "vest", vest_parts)
    return m, rigid, ["ValveBiped.Bip01_Spine1", "ValveBiped.Bip01_Spine2", "ValveBiped.Bip01_Spine4"]


def thigh_map(body, s):
    leg = (np.sign(body.cent[:, 0]) == s) & (np.abs(body.cent[:, 0]) > 0.8) & (np.abs(body.cent[:, 0]) < 9.0) & (np.abs(body.cent[:, 1]) < 7.0) & (body.cent[:, 2] > 22) & (body.cent[:, 2] < 40)
    c = body.cent[leg]
    cx, cy = np.median(c[:, 0]), np.median(c[:, 1])
    return body.radial((cx, cy, 0), (0, 0, 1), (0, -1, 0), 22, 40, leg), np.array([cx, cy])


def belt_point(body, theta, z, off=0.0):
    """Point on the battle belt's outer face at torso angle theta (0 = front, + toward +x) and height z."""
    bt = cached(body, "belt_tris", lambda b: tris_of(build_belt(b)[0]).reshape(-1, 3))
    q = bt[(bt[:, 2] > 44.6) & (bt[:, 2] < 49.2)]
    d = q[:, :2] - TORSO_C
    ang = np.arctan2(d[:, 0], -d[:, 1])
    da = np.abs(np.angle(np.exp(1j * (ang - theta))))
    r = np.linalg.norm(d[da < 0.06], axis=1).max() + off
    return np.array([TORSO_C[0] + r * np.sin(theta), TORSO_C[1] - r * np.cos(theta), z])


def hip_points(body):
    """Current body surface on the pelvis, thighs and lower spine (not the arms hanging beside the hips). Taken from
    the current mesh, not body.vpos (that's the original model's, with the stock belt still bulging round the hips)."""
    names = ("ValveBiped.Bip01_Pelvis", "ValveBiped.Bip01_Spine", "ValveBiped.Bip01_Spine1",
             "ValveBiped.Bip01_L_Thigh", "ValveBiped.Bip01_R_Thigh")
    T = body.tris[(body.cent[:, 2] > 24) & (body.cent[:, 2] < 50)]
    _, b = body.weights_near(T.mean(1), [x["name"] for x in body.bones])
    keep = np.isin(b[:, 0], [body.bone_index[n] for n in names])
    return T[keep].reshape(-1, 3)


def taut_path(pts, a, b, out, halfw, n=40):
    """Strap pulled taut from a to b over whatever is under it: the outer hull chain of `pts` within a band of
    half-width halfw around the plane through a, b and the outward direction `out`. Returns points + normals."""
    d = b - a; L = np.linalg.norm(d); d = d / L
    o = np.asarray(out, float) - d * (d @ out); o /= np.linalg.norm(o)
    w = np.cross(d, o)
    rel = pts - a
    sv, hv = rel @ d, rel @ o
    sel = (np.abs(rel @ w) < halfw) & (sv > 0.05) & (sv < L - 0.05) & (hv > 0) & (hv < 4.0)
    Q = sorted(zip(sv[sel], hv[sel]))
    ch = [(0.0, 0.0)]                                  # upper hull, start to end (monotone chain)
    for q in Q + [(L, 0.0)]:
        while len(ch) > 1 and (ch[-1][0] - ch[-2][0]) * (q[1] - ch[-2][1]) - (ch[-1][1] - ch[-2][1]) * (q[0] - ch[-2][0]) >= 0:
            ch.pop()
        ch.append(q)
    ch = resample(np.array(ch), n)
    ch = smooth_path(ch, 12)
    t = np.gradient(ch, axis=0)
    n2 = np.stack([-t[:, 1], t[:, 0]], 1); n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-9)
    n2 *= np.sign(n2[:, 1:2] + 1e-9)
    n2 = smooth_path(n2, 6)
    n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-9)
    P = a + ch[:, :1] * d + ch[:, 1:2] * o
    N = n2[:, :1] * d + n2[:, 1:2] * o
    return P, N


def hanger(m, body, theta, end, end_n, thigh, width=1.0, buckle_t=0.42):
    """Drop-leg hanger strap: a loop folded over the battle belt (with a snap), then pulled taut down over the hip
    to `end` (sewn onto the platform/pouch top, outward normal end_n), with a ladder-lock buckle and the
    strap's free end hanging below it."""
    n_start = m.n
    top = belt_point(body, theta, 44.35, 0.04)
    outd = np.array([np.sin(theta), -np.cos(theta), 0.0])
    # up the belt's outer face and on up, tucked under the plate carrier's cummerbund (hidden there)
    vt = cached(body, "vest_tris", lambda b: tris_of(cached(b, "vest", vest_parts)[0]).reshape(-1, 3))
    dv = vt[:, :2] - TORSO_C
    near = np.abs(np.angle(np.exp(1j * (np.arctan2(dv[:, 0], -dv[:, 1]) - theta)))) < 0.08
    zs = np.linspace(44.35, 51.8, 30)
    r = np.full(len(zs), np.linalg.norm(top[:2] - TORSO_C))
    for k, z in enumerate(zs):
        if z > 49.4:                                   # under the carrier: just inside its inner face
            m_ = near & (np.abs(vt[:, 2] - z) < 0.3)
            if m_.any():
                r[k] = min(r[k], np.linalg.norm(dv[m_], axis=1).min() - 0.09)
    r = np.convolve(np.pad(r, 3, mode="edge"), np.ones(7) / 7, "valid")
    Pl = np.stack([TORSO_C[0] + r * np.sin(theta), TORSO_C[1] - r * np.cos(theta), zs], 1)
    ribbon(m, Pl, np.repeat(outd[None], len(zs), 0), width, 0.07, "gear_webbing")
    # the hanger itself, taut over the hip/thigh from the belt's bottom edge to the platform
    pts = cached(body, "hip_pts", hip_points)
    P, N = taut_path(pts, top, np.asarray(end, float), outd + np.asarray(end_n, float), width / 2 + 0.25)
    blend = smoothstep((np.linspace(0, 1, len(N)) - 0.75) / 0.25)[:, None]      # lies flat on the platform at its end
    N = N * (1 - blend) + np.asarray(end_n, float) * blend
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    ribbon(m, P, N, width, 0.12, "gear_webbing")
    i = int(buckle_t * (len(P) - 1))
    tg = P[i + 1] - P[i - 1]
    A = frame_at(P[i], N[i], up=-tg)
    rounded_box(m, P[i] + N[i] * 0.2, A, (width / 2 + 0.14, 0.06, 0.3), 0.05, "gear_hardware", n=4)   # ladder lock
    # free end: doubled back out of the buckle, hanging down along the strap
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    j = np.searchsorted(s, s[i] + 1.4)
    tail = P[i:j + 1] + N[i:j + 1] * 0.2
    ribbon(m, tail, N[i:j + 1], width * 0.82, 0.07, "gear_webbing")
    # skinned pelvis -> thigh along its length (nearest-vertex weights flip between the two and kink it when posed)
    return ("blend", n_start, m.n, float(end[2]) - 0.5, top[2] - 1.0, thigh, "ValveBiped.Bip01_Pelvis")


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
    pouch(m, b + A[1] * 0.5 + A[2] * -0.2, n, 1.9, 4.6, 1.35, flap=True, tilt=0.12)    # holster body
    rounded_box(m, b + A[1] * 1.45 + A[2] * 2.35 + A[0] * 0.3, A, (0.75, 0.55, 0.6), 0.25, "gear_hardware", n=5)  # grip
    rigid.append((n0, m.n, b))
    # two hanger straps in a V from the belt to the platform's top corners
    for u, th in ((-0.85, -1.8), (0.85, -0.97)):          # belt anchors in the gaps between the belt pouches
        end = b + A[1] * 0.5 + A[2] * 2.75 + A[0] * u
        rigid.append(hanger(m, body, th, end, n, "ValveBiped.Bip01_R_Thigh", width=0.9))
    return m, rigid, ["ValveBiped.Bip01_Pelvis", "ValveBiped.Bip01_R_Thigh"]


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
    pouch(m, b, n, 2.9, 3.7, 1.45)
    rigid.append((n0, m.n, b))
    A = frame_at(b, n)
    # single hanger from the belt to the pouch's back panel top
    rigid.append(hanger(m, body, 0.97, b + A[2] * 1.65 + A[1] * 0.15, n, "ValveBiped.Bip01_L_Thigh", width=1.0))
    return m, rigid, ["ValveBiped.Bip01_Pelvis", "ValveBiped.Bip01_L_Thigh"]


def pack_panel(body, hw0, zp0, zp1, X0=-6.2, X1=6.2, Z0=43.0, Z1=63.0, RES=0.1):
    """Back-panel surface for a pack worn over the plate carrier: rear depth map of body + vest + belt, semi-rigid
    (partly bridges dents), smoothed. Returns by(x, z) -> y of the panel."""
    vt = tris_of(cached(body, "vest", vest_parts)[0])
    bt = tris_of(cached(body, "belt", build_belt)[0])
    D = back_depth(np.concatenate([body.tris, vt, bt]), X0, X1, Z0, Z1, RES)
    D[~np.isfinite(D)] = np.nanmin(D)
    M = D.copy()
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            if dx * dx + dy * dy <= 16:
                M = np.maximum(M, np.roll(np.roll(D, dy, 0), dx, 1))
    zrow = Z1 - (np.arange(M.shape[0]) + 0.5) * RES; xcol = X0 + (np.arange(M.shape[1]) + 0.5) * RES
    rr = np.where((zrow > zp0 - 0.6) & (zrow < zp1 + 0.6))[0]; cc = np.where(np.abs(xcol) < hw0 + 0.6)[0]
    STIFF = 0.3                                        # the straps/weight pull a padded panel in against the vest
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
    return by


def surf_normal(fn, u, v, e=2e-3):
    u = np.asarray(u, float); v = np.asarray(v, float)
    n = -np.cross(fn(u + e, v) - fn(u - e, v), fn(u, v + e) - fn(u, v - e))
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def uv_grid(u0, u1, v0, v1, nu, nv):
    return np.meshgrid(u0 + (u1 - u0) * (clustered(nu) + 1) / 2, v0 + (v1 - v0) * (clustered(nv) + 1) / 2, indexing="ij")


def ifak(mesh, front, sn, uc, vc, hu, hv, off):
    """IFAK (individual first aid kit) pouch on a pack's front surface front(u, v, off) / sn(u, v): padded rip-away
    pouch with a zip round its face, two pull tabs, a webbing pull handle on top and a black patch with the white
    Galactic Republic emblem (gear_patch_republic) on the front."""
    U, V = uv_grid(uc - hu, uc + hu, vc - hv, vc + hv, 25, 23)
    F, NF = pillow(mesh, front(U, V, off), sn(U, V), "gear_ocp", "gear_ocp", T=1.1, r_edge=0.5, pipe=0.07)
    nu, nv = F.shape[:2]
    k = 3                                              # zip: a ring inset from the seam on the face
    ring = [(i, k) for i in range(k, nu - k)] + [(nu - 1 - k, j) for j in range(k + 1, nv - k)] + \
           [(i, nv - 1 - k) for i in range(nu - 2 - k, k - 1, -1)] + [(k, j) for j in range(nv - 2 - k, k, -1)]
    tube(mesh, np.array([F[i, j] + NF[i, j] * 0.03 for i, j in ring]), 0.045, "gear_hardware", closed=True)
    for i in (int(nu * 0.38), int(nu * 0.62)):         # pull tabs hanging off the zip at the top
        p = F[i, nv - 1 - k] + NF[i, nv - 1 - k] * 0.06
        A = frame_at(p, NF[i, nv - 1 - k])
        rounded_box(mesh, p - A[2] * 0.28, A, (0.1, 0.04, 0.26), 0.04, "gear_hardware", n=3)
    # rip-away pull handle: webbing loop over the top seam
    a, b = F[int(nu * 0.4), -1], F[int(nu * 0.6), -1]
    nt = NF[nu // 2, -2]
    t = np.linspace(0, 1, 12)[:, None]
    mid = (a + b) / 2 + nt * 0.25 + np.array([0, 0, 0.45])
    hp = (1 - t) ** 2 * a + 2 * t * (1 - t) * mid + t ** 2 * b
    ribbon(mesh, hp, np.repeat((nt + np.array([0, 0, 1.0]))[None], len(hp), 0), 0.6, 0.08, "gear_webbing")
    # Republic emblem printed straight on the face: one alpha-tested surface just proud of it (no patch).
    # u runs +x -> -x and v top -> bottom (pack faces +y: seen from behind the wearer, +x is on the viewer's left;
    # write_smd stores 1 - v, so v = 0 is the image top in game). Square on the face, centred.
    Fs = F + NF * 0.025
    su = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Fs[:, nv // 2], axis=0), axis=-1))])
    sv = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Fs[nu // 2, :], axis=0), axis=-1))])
    side = 0.56 * min(su[-1], sv[-1])                # square on the flat of the face, a touch below centre
    cu, cv = su[-1] / 2, sv[-1] / 2 - 0.06
    # resample the face grid at exactly square bounds (fractional indices from arc length, bilinear)
    t = np.linspace(-0.5, 0.5, 17)
    fi = np.interp(cu - t * side, su, np.arange(nu))  # u runs +x -> -x: reversed
    fj = np.interp(cv - t * side, sv, np.arange(nv))  # v top -> bottom
    def bil(A):
        i = np.clip(np.floor(fi).astype(int), 0, nu - 2); a = (fi - i)[:, None, None]
        j = np.clip(np.floor(fj).astype(int), 0, nv - 2); b = (fj - j)[None, :, None]
        return ((1 - a) * (1 - b) * A[i][:, j] + a * (1 - b) * A[i + 1][:, j]
                + (1 - a) * b * A[i][:, j + 1] + a * b * A[i + 1][:, j + 1])
    G, Ng = bil(Fs), bil(NF)
    Ng = Ng / np.linalg.norm(Ng, axis=-1, keepdims=True)
    UVt = np.stack(np.meshgrid(t + 0.5, t + 0.5, indexing="ij"), -1)
    gn, gm = G.shape[:2]
    f = grid_faces(gn, gm)
    tri = G.reshape(-1, 3)[f[0]]
    if np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ Ng.reshape(-1, 3)[f[0][0]] < 0:
        f = f[:, ::-1]
    mesh.add(G, Ng, UVt, f, "gear_decal_republic")


def build_backpack(body):
    """Field rucksack worn over the plate carrier: contoured back panel resting on the back plate bag, boxy stuffed
    main bag with a domed top lid and lid straps, MOLLE rows across the upper front, a big flapped front pocket with
    two closure straps, sustainment pouches on both sides, bottom compression strap; optional harness (PACK_HARNESS)."""
    vm, _, front, back = cached(body, "vest", vest_parts)
    bm = cached(body, "belt", build_belt)[0]
    vt, bt = tris_of(vm), tris_of(bm)
    m = Mesh()

    hw0, zp0, zp1 = 4.9, 45.6, 61.4
    Hp = zp1 - zp0
    by = pack_panel(body, hw0, zp0, zp1)

    def hw(v):
        return hw0 * (1 - 0.04 * np.asarray(v))           # nearly straight sides (field ruck, not a tapered daypack)

    def base(u, v):
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        x = u * hw(v); z = zp0 + v * Hp
        return np.stack([x, by(x, z), z], -1)

    def snormal(fn, u, v, e=2e-3):
        u = np.asarray(u, float); v = np.asarray(v, float)
        n = -np.cross(fn(u + e, v) - fn(u - e, v), fn(u, v + e) - fn(u, v - e))
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)

    def thick(u, v):
        u = np.asarray(u, float); v = np.asarray(v, float)
        return (3.0 + 0.7 * np.exp(-((v - 0.35) / 0.45) ** 2)) * (1 - 0.06 * u * u)    # boxy, a little fuller low

    def prof(u, v):
        u = np.asarray(u, float); v = np.asarray(v, float)
        du = np.clip(1 - np.abs(u), 0, None) * hw(v)
        # squarish bottom, well-rounded top (the lid's dome)
        return thick(u, v) * edge_profile(du, 1.3) * edge_profile(v * Hp, 0.9) * edge_profile((1 - v) * Hp, 2.2)

    def front0(u, v):
        return base(u, v) + snormal(base, u, v) * prof(u, v)[..., None]

    def front(u, v, off=0.0):
        p = front0(u, v)
        return p + snormal(front0, u, v) * off if off else p

    def grid(u0, u1, v0, v1, nu, nv):
        return np.meshgrid(u0 + (u1 - u0) * (clustered(nu) + 1) / 2, v0 + (v1 - v0) * (clustered(nv) + 1) / 2, indexing="ij")

    n_rigid0 = m.n
    U, V = np.meshgrid(clustered(41), (clustered(51) + 1) / 2, indexing="ij")
    def wrap_uv(F):                                    # unwrap round the side walls: no stretching on the gussets
        ymax = F[..., 1].max(1, keepdims=True)
        u = F[..., 0] + np.sign(U) * (ymax - F[..., 1])
        return np.stack([u / TILE_CAMO, F[..., 2] / TILE_CAMO], -1)
    pillow(m, base(U, V), (0, 1.0, 0), "gear_ocp", "gear_webbing", prof=prof(U, V), pipe=0.09, uv_front=wrap_uv)

    # ---- top lid: stuffed flap over the dome, down the upper front, piped edge
    UL, VL = grid(-0.97, 0.97, 0.74, 1.0, 31, 17)
    FL, NL = pillow(m, front(UL, VL, 0.03), snormal(front0, UL, VL), "gear_ocp", "gear_webbing", T=0.65, r_edge=0.45,
                    pipe=0.08)
    # two lid straps from over the dome down the front to buckles on the MOLLE field
    for us in (-0.42, 0.42):
        i = np.argmin(np.abs(UL[:, 0] - us))
        top = FL[i, ::-1] + NL[i, ::-1] * 0.03                     # over the lid, top -> front edge
        v2 = np.linspace(0.74, 0.6, 8)
        lower = front(np.full_like(v2, us), v2, 0.04)
        path = np.concatenate([top, lower[1:]])
        nrm = np.concatenate([NL[i, ::-1], snormal(front0, np.full_like(v2, us), v2)[1:]])
        path = smooth_path(path, 2)
        ribbon(m, path, nrm, 0.75, 0.1, "gear_webbing")
        p = front(us, 0.64, 0.16); A = frame_at(p, snormal(front0, us, 0.64))
        rounded_box(m, p, A, (0.5, 0.09, 0.3), 0.06, "gear_hardware", n=4)          # side-release buckle
        rounded_box(m, p + A[2] * 0.42, A, (0.42, 0.07, 0.16), 0.05, "gear_hardware", n=3)

    # ---- MOLLE field across the upper front: rows of webbing stitched to the bag
    for vz in np.linspace(0.53, 0.71, 4):
        u = np.linspace(-0.86, 0.86, 61)
        ribbon(m, front(u, vz, 0.01), snormal(front0, u, vz), 0.55, 0.13, "gear_ocp_molle")
        for ut in np.linspace(-0.86, 0.86, 9):                     # bar-tacks between the channels
            p = front(ut, vz, 0.15); A = frame_at(p, snormal(front0, ut, vz))
            rounded_box(m, p, A, (0.05, 0.02, 0.27), 0.02, "gear_webbing", n=2)

    # ---- IFAK in the middle of the MOLLE field, between the lid straps
    ifak(m, front, lambda u, v: snormal(front0, u, v), 0.0, 0.62, 0.3, 0.085, 0.15)

    # ---- two frag grenades clipped by their spoons to the MOLLE field (2nd row), outside the lid straps (own jiggle bones,
    # so they're rigged separately from the bag's rigid range: collected here, appended after it below)
    gren_rig = []
    for us in (-0.68, 0.68):
        gren_rig.append(("pending", us))

    # ---- big front pocket, lower middle: stuffed, with a flap and two vertical closure straps
    UP, VP = grid(-0.7, 0.7, 0.05, 0.47, 29, 25)
    FP, NP_ = pillow(m, front(UP, VP, 0.02), snormal(front0, UP, VP), "gear_ocp", "gear_ocp", T=1.4, r_edge=0.55,
                     pipe=0.08)
    j0 = int(FP.shape[1] * 0.58)
    FF, NF = pillow(m, FP[:, j0:] + NP_[:, j0:] * 0.03, NP_[:, j0:], "gear_ocp", "gear_webbing", T=0.22, r_edge=0.2,
                    pipe=0.06)
    for us in (-0.4, 0.4):
        i = np.argmin(np.abs(UP[:, 0] - us))
        lift = np.where(np.arange(FP.shape[1]) >= j0, 0.3, 0.05)
        lift = np.convolve(np.pad(lift, 2, mode="edge"), np.ones(5) / 5, "valid")
        path = FP[i, 2:] + NP_[i, 2:] * lift[2:, None]
        ribbon(m, path, NP_[i, 2:], 0.7, 0.08, "gear_webbing")
        k = j0 - 1
        A = frame_at(FP[i, k], NP_[i, k])
        rounded_box(m, FP[i, k] + NP_[i, k] * 0.32, A, (0.46, 0.09, 0.32), 0.06, "gear_hardware", n=4)
    # unit patch on the pocket's flap, between the two closure straps
    pack_patch(m, FF, NF, FF.shape[1] // 2, 0.03, PACK_PATCH_W_RUCK)

    # ---- sustainment pouches on both side walls: puffy, flapped, narrower than the bag, a vertical closure strap
    for sx in (-1, 1):
        vz = 0.42
        zc = zp0 + vz * Hp
        xw = sx * (hw(vz) - 0.12)
        yb = float(by(xw, zc)); t = float(thick(sx * 0.9, vz))
        yc, pw, ph = yb + t * 0.5, t * 0.74, 6.0
        n = np.array([sx, 0.0, 0.0])
        Y, Z = np.meshgrid(yc + pw / 2 * clustered(23), zc + ph / 2 * clustered(29), indexing="ij")
        B = np.stack([np.full_like(Y, xw), Y, Z], -1)
        FS, NS = pillow(m, B, n, "gear_ocp", "gear_ocp", T=1.9, r_edge=0.75, pipe=0.08)
        js = int(FS.shape[1] * 0.66)
        pillow(m, FS[:, js:] + NS[:, js:] * 0.03, NS[:, js:], "gear_ocp", "gear_webbing", T=0.22, r_edge=0.2, pipe=0.06)
        ic = FS.shape[0] // 2
        lift = np.where(np.arange(FS.shape[1]) >= js, 0.3, 0.05)
        lift = np.convolve(np.pad(lift, 2, mode="edge"), np.ones(5) / 5, "valid")
        ribbon(m, FS[ic, 3:] + NS[ic, 3:] * lift[3:, None], NS[ic, 3:], 0.65, 0.08, "gear_webbing")
        A = frame_at(FS[ic, js - 1], NS[ic, js - 1])
        rounded_box(m, FS[ic, js - 1] + NS[ic, js - 1] * 0.32, A, (0.42, 0.09, 0.3), 0.06, "gear_hardware", n=4)

    # ---- bottom compression strap round the base, under the front pocket
    u = np.linspace(-1, 1, 81)
    ribbon(m, front(u, 0.035, 0.02), snormal(front0, u, 0.035), 0.6, 0.08, "gear_webbing")

    # grab handle on top of the lid
    i0, i1 = np.argmin(np.abs(UL[:, 0] + 0.2)), np.argmin(np.abs(UL[:, 0] - 0.2))
    a, b2 = FL[i0, -3], FL[i1, -3]
    t = np.linspace(0, 1, 14)[:, None]
    mid = (a + b2) / 2 + np.array([0, 0.1, 0.7])
    hp = (1 - t) ** 2 * a + 2 * t * (1 - t) * mid + t ** 2 * b2
    ribbon(m, hp, np.repeat([[0, 0.3, 1.0]], len(hp), 0), 0.9, 0.12, "gear_webbing")
    rigid = [(n_rigid0, m.n, base(0.0, 0.5))]
    for _, us in gren_rig:
        rigid.append(grenade_hang(m, body, f"ss_gren_ruck_{'L' if us > 0 else 'R'}", "ValveBiped.Bip01_Spine4",
                                  front(us, 0.59, 0.13), snormal(front0, us, 0.59)))

    if PACK_HARNESS:
        # ---- padded S-curve shoulder straps, taut over the vest's shoulders, from the pack top to mid-chest
        pts = np.concatenate([body.tris.reshape(-1, 3), vm.arrays()[0]])
        pad_paths = []
        pad_mesh = Mesh()
        # Centreline |x| by angle round the shoulder (seen from the side; 0 = chest, 90 = top, 180 = back):
        # close-set where they leave the pack, fanning out over the trapezius (on top of the vest's own straps),
        # then the S-curve sweeping out over the collarbone toward the armpit.
        YC, ZC = TORSO_C[1], 54.0
        X_PACK, X_TOP, X_CHEST = 2.2, 3.9, 5.5
        def strap_x(y, z):
            a = np.degrees(np.arctan2(np.asarray(z) - ZC, -(np.asarray(y) - YC)))
            a = np.where(a < -90, a + 360, a)
            back = X_TOP + (X_PACK - X_TOP) * smoothstep((a - 95) / 50)
            return np.where(a > 90, back, X_TOP + (X_CHEST - X_TOP) * smoothstep((82 - a) / 62))
        for s in (-1, 1):
            zf, zb = 54.4, zp1 - 1.0
            xf = X_CHEST
            band = pts[(np.abs(s * pts[:, 0] - xf) < 0.75) & (np.abs(pts[:, 2] - zf) < 0.3) & (pts[:, 1] < TORSO_C[1])]
            P, N = curved_strap(pts, s, strap_x, 0.8, (band[:, 1].min(), zf), (float(by(s * X_PACK, zb)), zb), 0.1, zf - 0.5)
            for mesh in (m, pad_mesh):
                strap_pad(mesh, P, N, 2.0, 0.5, "gear_black", "gear_webbing", r_edge=0.28, curl=0.08)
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


def build_assault_pack(body):
    """3-day assault pack (second backpack option): rounded-top clamshell body with a zip round its shoulder, big lower
    front pocket with MOLLE rows, smaller rounded admin pocket above it, two compression straps on each side, grab
    handle. Same back panel fit as the rucksack, no harness."""
    m = Mesh()
    hw0, zp0, zp1 = 4.3, 46.6, 60.2
    Hp = zp1 - zp0
    by = pack_panel(body, hw0, zp0, zp1)
    RC = 2.3                                           # radius of the rounded top corners (outline)

    def hw(v):
        h = np.asarray(v, float) * Hp
        t = np.clip((h - (Hp - RC)) / RC, 0, 1)
        return hw0 - RC * (1 - np.sqrt(1 - t * t))

    def base(u, v):
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        x = u * hw(v); z = zp0 + v * Hp
        return np.stack([x, by(x, z), z], -1)

    def thick(u, v):
        u = np.asarray(u, float); v = np.asarray(v, float)
        return (2.2 + 0.6 * np.exp(-((v - 0.4) / 0.4) ** 2)) * (1 - 0.08 * u * u)

    def prof(u, v):
        u = np.asarray(u, float); v = np.asarray(v, float)
        du = np.clip(1 - np.abs(u), 0, None) * hw(v)
        return thick(u, v) * edge_profile(du, 1.15) * edge_profile(v * Hp, 0.8) * edge_profile((1 - v) * Hp, 1.4)

    def front0(u, v):
        return base(u, v) + surf_normal(base, u, v) * prof(u, v)[..., None]

    def front(u, v, off=0.0):
        p = front0(u, v)
        return p + surf_normal(front0, u, v) * off if off else p

    def sn(u, v):
        return surf_normal(front0, u, v)

    n0 = m.n
    U, V = np.meshgrid(clustered(37), (clustered(45) + 1) / 2, indexing="ij")
    def wrap_uv(F):
        ymax = F[..., 1].max(1, keepdims=True)
        u = F[..., 0] + np.sign(U) * (ymax - F[..., 1])
        return np.stack([u / TILE_CAMO, F[..., 2] / TILE_CAMO], -1)
    pillow(m, base(U, V), (0, 1.0, 0), "gear_ocp", "gear_webbing", prof=prof(U, V), pipe=0.09, uv_front=wrap_uv)

    # clamshell zip round the bag's shoulder, two pulls at the top
    phi = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    su = np.sign(np.cos(phi)) * np.abs(np.cos(phi)) ** 0.3; sv = np.sign(np.sin(phi)) * np.abs(np.sin(phi)) ** 0.3
    vv = 0.5 + sv * (0.5 - 0.55 / Hp); uu = su * (1 - 0.55 / hw(vv))
    tube(m, front(uu, vv, 0.01), 0.06, "gear_hardware", closed=True)
    for us in (-0.3, 0.26):
        vz = 1 - 0.55 / Hp
        p = front(us, vz, 0.05); A = frame_at(p, sn(us, vz))
        rounded_box(m, p - A[2] * 0.3, A, (0.12, 0.05, 0.3), 0.04, "gear_hardware", n=3)

    # big lower front pocket: MOLLE face, rows of webbing, zip along its top
    UP, VP = uv_grid(-0.8, 0.8, 0.05, 0.56, 29, 25)
    FP, NP_ = pillow(m, front(UP, VP, 0.02), sn(UP, VP), "gear_ocp_molle", "gear_ocp", T=1.2, r_edge=0.5, pipe=0.08,
                     tile=(TILE_MOLLE, TILE_MOLLE))
    for jr in np.linspace(int(FP.shape[1] * 0.18), int(FP.shape[1] * 0.72), 4).astype(int):   # MOLLE rows
        ribbon(m, FP[3:-3, jr] + NP_[3:-3, jr] * 0.01, NP_[3:-3, jr], 0.5, 0.12, "gear_ocp_molle")
        for ii in np.linspace(3, FP.shape[0] - 4, 8).astype(int):
            A = frame_at(FP[ii, jr], NP_[ii, jr])
            rounded_box(m, FP[ii, jr] + NP_[ii, jr] * 0.14, A, (0.05, 0.02, 0.26), 0.02, "gear_webbing", n=2)
    jz = int(FP.shape[1] * 0.86)
    tube(m, FP[4:-4, jz] + NP_[4:-4, jz] * 0.03, 0.05, "gear_hardware")
    # unit patch on the MOLLE (velcro'd over the rows), between the grenades
    pack_patch(m, FP, NP_, int(FP.shape[1] * 0.55), 0.19)

    # two frag grenades clipped by their spoons to the pocket's MOLLE (2nd row) (rigged after the bag's rigid range, below)
    jtop = np.linspace(int(FP.shape[1] * 0.18), int(FP.shape[1] * 0.72), 4).astype(int)[1]   # 2nd row up
    gren_hooks = []
    for us in (-0.45, 0.45):
        i = np.argmin(np.abs(UP[:, 0] - us))
        gren_hooks.append((us, FP[i, jtop] + NP_[i, jtop] * 0.13, NP_[i, jtop]))

    # smaller admin pocket above it, rounded top, zipped
    UA, VA = uv_grid(-0.6, 0.6, 0.6, 0.86, 25, 19)
    FA, NA = pillow(m, front(UA, VA, 0.02), sn(UA, VA), "gear_ocp", "gear_ocp", T=0.75, r_edge=0.55, pipe=0.07)
    ja = int(FA.shape[1] * 0.8)
    tube(m, FA[4:-4, ja] + NA[4:-4, ja] * 0.03, 0.05, "gear_hardware")
    ic = FA.shape[0] // 2 + 3
    A = frame_at(FA[ic, ja], NA[ic, ja])
    rounded_box(m, FA[ic, ja] + NA[ic, ja] * 0.06 - A[2] * 0.3, A, (0.1, 0.05, 0.28), 0.04, "gear_hardware", n=3)

    # IFAK on the admin pocket, top middle of the pack
    ifak(m, front, sn, 0.0, 0.735, 0.33, 0.09, 0.8)

    # compression straps: two per side, from the back panel seam round the side wall to a buckle at the front edge
    for sx in (-1, 1):
        for vz in (0.3, 0.68):
            u = sx * np.linspace(1.0, 0.8, 24)
            path = front(u, np.full_like(u, vz), 0.03)
            ribbon(m, path, sn(u, np.full_like(u, vz)), 0.7, 0.09, "gear_webbing")
            p = front(sx * 0.9, vz, 0.15); A = frame_at(p, sn(sx * 0.9, vz))
            rounded_box(m, p, A, (0.32, 0.08, 0.44), 0.06, "gear_hardware", n=4)

    # grab handle on top
    a, b2 = front(-0.2, 0.985), front(0.2, 0.985)
    t = np.linspace(0, 1, 14)[:, None]
    mid = (a + b2) / 2 + np.array([0, 0.15, 0.7])
    hp = (1 - t) ** 2 * a + 2 * t * (1 - t) * mid + t ** 2 * b2
    ribbon(m, hp, np.repeat([[0, 0.3, 1.0]], len(hp), 0), 0.9, 0.12, "gear_webbing")
    rig = [(n0, m.n, base(0.0, 0.5))]
    for us, hk, nn in gren_hooks:
        rig.append(grenade_hang(m, body, f"ss_gren_assault_{'L' if us > 0 else 'R'}", "ValveBiped.Bip01_Spine4", hk, nn))
    return m, rig, ["ValveBiped.Bip01_Spine2", "ValveBiped.Bip01_Spine4"]


# ======================================================================= output
def weights_for(body, mesh, rigid, allowed):
    P, N, UV, F, mats = mesh.arrays()
    w, b = body.weights_near(P, allowed)
    for r in rigid:
        if r[0] == "bone":                             # ("bone", n0, n1, bone_index): fully on one (jiggle) bone
            _, n0, n1, bi = r
            w[n0:n1] = 0; w[n0:n1, 0] = 1; b[n0:n1] = 0; b[n0:n1, 0] = bi
            continue
        if r[0] == "blend":                            # ("blend", n0, n1, z_lo, z_hi, bone_lo, bone_hi): 2-bone fade by height
            _, n0, n1, zl, zh, bl, bh = r
            t = smoothstep((P[n0:n1, 2] - zl) / (zh - zl))
            w[n0:n1] = 0; w[n0:n1, 0] = 1 - t; w[n0:n1, 1] = t
            b[n0:n1] = 0; b[n0:n1, 0] = body.bone_index[bl]; b[n0:n1, 1] = body.bone_index[bh]
            continue
        if r[0] == "mix":                              # ("mix", n0, n1, [(bone name, weight), ...]): same weights for all
            _, n0, n1, links = r
            w[n0:n1] = 0; b[n0:n1] = 0
            for k, (bn, wt) in enumerate(links):
                w[n0:n1, k] = wt; b[n0:n1, k] = body.bone_index[bn]
            continue
        n0, n1, pt = r
        rw, rb = body.weights_near(np.asarray(pt)[None], allowed)
        w[n0:n1], b[n0:n1] = rw[0], rb[0]
    return w, b


def write_smd(path, body, mesh, w, b):
    P, N, UV, F, mats = mesh.arrays()
    L = ["version 1", "nodes"]
    for i, bn in enumerate(body.all_bones()):
        L.append(f'{i} "{bn["name"]}" {bn["parent"]}')
    L += ["end", "skeleton", "time 0"]
    for i, bn in enumerate(body.all_bones()):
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
    L = ["version 1", "nodes"] + [f'{i} "{bn["name"]}" {bn["parent"]}' for i, bn in enumerate(body.all_bones())]
    L += ["end", "skeleton", "time 0"]
    for i, bn in enumerate(body.all_bones()):
        p, r = bn["pos"], bn["rot"]
        L.append(f"{i} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {r[0]:.6f} {r[1]:.6f} {r[2]:.6f}")
    L += ["end"]
    path.write_text("\n".join(L) + "\n")


# ======================================================================= shoulder patch + emblem
# Unit patch on the right (wearer's right = -x) pauldron: "AIRBORNE" tab over the eagle shield
# (textures/reference/patch_airborne.png -> gear_patch_airborne, alpha-tested). Placed on the outer face of the shoulder
# bell, its up along the upper arm toward the shoulder so it reads upright with the arms down; skinned like the pauldron.
PATCH_H = 4.0                      # height (units ~ inches) incl. the tab; width from the image aspect
PATCH_AT = 2.7                     # search start: this far down the upper arm from the shoulder joint...
PATCH_FWD = -0.3                   # ...on the outer side, turned this much (radians) toward the front (negative: back; the idle pose turns the arm inward)
PATCH_IMG_ASPECT = 134 / 190       # width / height of the reference image
# Coruscant Guard emblem printed in black on the left (+x) pauldron (textures/reference/emblem_coruscant_guard.png ->
# gear_decal_coruscant), placed the same way
EMBLEM_H = 3.9
EMBLEM_AT = 2.7
EMBLEM_FWD = -0.3
EMBLEM_IMG_ASPECT = 241 / 209


def ray_hits(T, o, d):
    """Distances along d from o to the triangles T (k,3,3) it hits (Moller-Trumbore), sorted."""
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    pv = np.cross(d, e2); det = (e1 * pv).sum(1)
    ok = np.abs(det) > 1e-9; inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
    tv = o - T[:, 0]; u = (tv * pv).sum(1) * inv
    qv = np.cross(tv, e1); v = (qv @ d) * inv; t = (qv * e2).sum(1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    return np.sort(t[hit])


PLATE_NUDGE = {"R": (0.0, -0.45), "L": (0.0, 0.0)}   # decal centre offset from the plate's centre (across, up), units


def plate_centre(T, o, out, up, right, step=0.25):
    """Centre (across, up offsets from o) of the shoulder plate's outward face as seen along -out: the connected region
    round the outermost point whose surface is high (within 1.6 of it) and faces out (slope < 1)."""
    from collections import deque
    xs = np.arange(-4, 4.01, step); ys = np.arange(8, -6.01, -step)
    D = np.full((len(ys), len(xs)), np.nan)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            t = ray_hits(T, o + right * x + up * y + out * 9, -out)
            if len(t):
                D[j, i] = 9 - t[0]
    gy, gx = np.gradient(np.nan_to_num(D, nan=-20), step)
    face = np.isfinite(D) & (D > np.nanmax(D) - 1.6) & (np.hypot(gx, gy) < 1.0)
    seen = np.zeros_like(face); dq = deque([np.unravel_index(np.nanargmax(D), D.shape)])
    while dq:
        j, i = dq.popleft()
        if 0 <= j < face.shape[0] and 0 <= i < face.shape[1] and face[j, i] and not seen[j, i]:
            seen[j, i] = True; dq.extend(((j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)))
    J, I = np.nonzero(seen)
    return (xs[I].min() + xs[I].max()) / 2, (ys[J].min() + ys[J].max()) / 2


def shoulder_decal(m, body, side, mat, height, aspect, at, fwd):
    """Alpha-tested decal on the outer face of a shoulder bell (side "R" = wearer's right, -x; "L" = +x), `height` tall
    along the curved surface, centred on the plate's outward face (plate_centre, searched from `at` units down the upper
    arm, + PLATE_NUDGE), facing out turned `fwd` radians toward the front."""
    ua = body.bones[body.bone_index[f"ValveBiped.Bip01_{side}_UpperArm"]]["world"][:3, 3]
    fa = body.bones[body.bone_index[f"ValveBiped.Bip01_{side}_Forearm"]]["world"][:3, 3]
    ax = (fa - ua) / np.linalg.norm(fa - ua)                       # down the arm
    sx = -1 if side == "R" else 1
    out = np.cross(ax, [0, 1.0, 0]); out = out if out[0] * sx > 0 else -out   # outward, perpendicular to the arm
    out = np.cos(fwd) * out + np.sin(fwd) * np.array([0, -1.0, 0])
    out -= ax * (out @ ax); out /= np.linalg.norm(out)
    T = body.tris[np.linalg.norm(body.cent - (ua + ax * at), axis=1) < 12]
    o = ua + ax * at
    up = -ax - out * (-ax @ out); up /= np.linalg.norm(up)
    right = np.cross(up, out)                                       # viewer's right, looking at the patch
    px, py = plate_centre(T, o, out, up, right)
    nx, ny = PLATE_NUDGE[side]
    o = o + right * (px + nx) + up * (py + ny)
    c = o + out * ray_hits(T, o, out)[-1]                           # outermost surface along `out`
    W, H = height * aspect, height
    hx, hy = W / 2, H / 2
    for _ in range(3):                                              # rescale so the size holds along the curved bell
        X, Y = np.meshgrid(np.linspace(-hx, hx, 15), np.linspace(hy, -hy, 21), indexing="ij")
        G = np.zeros(X.shape + (3,))
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                q = c + right * X[i, j] + up * Y[i, j] + out * 4
                t = ray_hits(T, q, -out)
                G[i, j] = q - out * (t[0] if len(t) else 4)
        Lu = np.linalg.norm(np.diff(G[:, 10], axis=0), axis=1).sum(); Lv = np.linalg.norm(np.diff(G[7], axis=0), axis=1).sum()
        hx *= W / Lu; hy *= H / Lv
    N = grid_normals(G)
    if (N.reshape(-1, 3) @ out).mean() < 0:
        N = -N
    G = G + N * 0.045
    UV = np.stack(np.meshgrid(np.linspace(0, 1, G.shape[0]), np.linspace(0, 1, G.shape[1]), indexing="ij"), -1)
    f = grid_faces(*G.shape[:2])
    tri = G.reshape(-1, 3)[f[0]]
    if np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ N.reshape(-1, 3)[f[0][0]] < 0:
        f = f[:, ::-1]
    m.add(G, N, UV, f, mat)


def build_patch(body):
    """Both shoulders: the AIRBORNE unit patch on the right, the Coruscant Guard emblem printed on the left."""
    m = Mesh()
    shoulder_decal(m, body, "R", "gear_patch_airborne", PATCH_H, PATCH_IMG_ASPECT, PATCH_AT, PATCH_FWD)
    shoulder_decal(m, body, "L", "gear_decal_coruscant", EMBLEM_H, EMBLEM_IMG_ASPECT, EMBLEM_AT, EMBLEM_FWD)
    bones = [f"ValveBiped.Bip01_{sd}_{b}" for sd in "RL" for b in ("UpperArm", "Forearm", "Trapezius")]
    return m, [], bones


# ======================================================================= wrist computer (right forearm screen)
# A wrist computer strapped to the back of the wearer's right forearm (the side the back of the hand faces): a dark
# curved housing wrapped round the gauntlet, a recessed self-illuminated screen (gear_wrist_screen, $selfillum, see
# gear_textures.wrist_screen) inside a raised bezel, three side buttons on the thumb side, and two webbing straps round
# the arm (ladder-lock buckle underneath). Rigid on the forearm bone. The QC gets an attachment "wrist_screen" just in
# front of the screen and "wrist_screen_aim" further out along its normal: the lua (signalshock_gear.lua) shines a
# projected light from the one toward the other, so the screen lights what's in front of it (not the arm it's on).
WRIST_H = (3.5, 8.3)               # span along the forearm (units from the elbow joint toward the wrist)
WRIST_HALF_W = 1.3                 # half width across the arm (arc length on the housing's base)
WRIST_TURN = -0.22                 # radians from the back of the forearm toward the thumb side (negative)
WRIST_T = 0.36                     # housing thickness
WRIST_BEZEL = 0.2                  # bezel width round the screen
WRIST_LIGHT_OUT = 0.4              # light origin: this far out from the screen's centre (just clear of the bezel)
WRIST_AIM_OUT = 4.0                # aim point: further out along the screen's normal (the lua aims the light along it)


class ArmFrame:
    """Bent local coordinates round the forearm: (s across the arm, arc length on the base; h along the arm from the
    elbow joint; n out from the base), base radius rb(h) linear in h (a cone round the bone axis)."""
    def __init__(self, R, turn, c0, c1):
        self.R, self.turn, self.c0, self.c1 = R, turn, c0, c1

    def rb(self, h):
        return self.c0 + self.c1 * h

    def world(self, L):
        s, h, n = L[..., 0], L[..., 1], L[..., 2]
        rr = self.rb(h); th = self.turn + s / rr
        d = np.cos(th)[..., None] * self.R.d0 + np.sin(th)[..., None] * self.R.d1
        return self.R.o + h[..., None] * self.R.a + (rr + n)[..., None] * d

    def axes(self, L):
        """(..., 3, 3): rows = unit e_s (round the arm), e_h (along it), e_n (out)."""
        th = self.turn + L[..., 0] / self.rb(L[..., 1])
        d = np.cos(th)[..., None] * self.R.d0 + np.sin(th)[..., None] * self.R.d1
        t = -np.sin(th)[..., None] * self.R.d0 + np.cos(th)[..., None] * self.R.d1
        return np.stack([t, np.broadcast_to(self.R.a, d.shape), d], -2)


def bent_box(mesh, F, center, half, r, mat, n=9, tile=TILE_WEB):
    """rounded_box built in an ArmFrame's bent coordinates (centre/half in (s, h, n)): follows the arm's curve."""
    center = np.asarray(center, float); half = np.asarray(half, float)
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
            L = center + ii + nl * r
            P = F.world(L); Nw = np.einsum("...i,...ij->...j", nl, F.axes(L))
            uvp = np.stack([L[..., u_ax], L[..., v_ax]], -1) / tile + ax * 0.31
            f = grid_faces(n, n)
            tri = P.reshape(-1, 3)[f[0]]
            if np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ Nw.reshape(-1, 3)[f[0][0]] < 0:
                f = f[:, ::-1]
            mesh.add(P, Nw, uvp, f, mat)


def arc_forearm_tris(o, ax, L):
    """The ARC gauntlet's triangles round the right forearm (bind pose), as extra surface for the wristpad."""
    T = mdlmesh.load(ARC_MDL)["armor_arc"]["pos"].astype(np.float64)
    q = T.mean(1) - o; tq = q @ ax
    sel = (tq > -0.5) & (tq < L + 0.5) & (np.linalg.norm(q - tq[:, None] * ax, axis=1) < 5.0) & (T.mean(1)[:, 0] < 0)
    return T[sel]


def build_wristpad(body, arc=False):
    """arc: fitted over the ARC gauntlet (worn with the ARC equipment) instead of the body's forearm; its light
    attachments are wrist_screen_arc / wrist_screen_arc_aim."""
    bi = body.bone_index
    fo = body.bones[bi["ValveBiped.Bip01_R_Forearm"]]["world"]
    hand = body.bones[bi["ValveBiped.Bip01_R_Hand"]]["world"][:3, 3]
    o = fo[:3, 3]
    L = np.linalg.norm(hand - o); ax = (hand - o) / L
    # back of the forearm: the right hand's thumb points along -y in the bind pose, so its back faces ax x (-y)
    d0 = np.cross(ax, [0, -1.0, 0])
    q = body.cent - o; tq = q @ ax
    sel = (tq > -0.5) & (tq < L + 0.5) & (np.linalg.norm(q - tq[:, None] * ax, axis=1) < 4.0)
    R = body.radial(o, ax, d0, 0.0, L, sel, nth=360, nh=115, extra=arc_forearm_tris(o, ax, L) if arc else None).wrapped()
    h0, h1 = WRIST_H
    strap_off, strap_t = 0.03, 0.09
    # housing base: a cone just clear of the gauntlet (and the straps under it), bridging its dents
    hs = np.linspace(h0, h1, 25)
    phi = (WRIST_HALF_W + 0.1) / 2.0
    ths = WRIST_TURN + np.linspace(-phi, phi, 31)
    need = np.array([R.r(ths, np.full_like(ths, h)).max() for h in hs]) + strap_off + strap_t + 0.04
    c1, c0 = np.polyfit(hs, need, 1)
    c0 += max(0.0, (need - (c0 + c1 * hs)).max())
    F = ArmFrame(R, WRIST_TURN, c0, c1)
    m = Mesh()
    hc, hh = (h0 + h1) / 2, (h1 - h0) / 2
    bent_box(m, F, (0, hc, WRIST_T / 2), (WRIST_HALF_W, hh, WRIST_T / 2), 0.14, "gear_hardware_worn", n=15)
    # raised bezel round the screen
    sw, sh, bz, bh = WRIST_HALF_W - WRIST_BEZEL, hh - WRIST_BEZEL, 0.09, 0.05
    for c, hf in (((0, h0 + WRIST_BEZEL - bz / 2, 0), (sw + bz, bz / 2, 0)), ((0, h1 - WRIST_BEZEL + bz / 2, 0), (sw + bz, bz / 2, 0)),
                  ((-sw - bz / 2, hc, 0), (bz / 2, sh, 0)), ((sw + bz / 2, hc, 0), (bz / 2, sh, 0))):
        bent_box(m, F, (c[0], c[1], WRIST_T + bh / 2 - 0.02), (hf[0], hf[1], bh / 2 + 0.02), 0.03, "gear_hardware_worn", n=5)
    # screen: u from the wrist end (left, as the wearer reads it with the forearm across the chest) to the elbow end,
    # v = 0 (top) on the little-finger side
    S, H = np.meshgrid(np.linspace(sw, -sw, 13), np.linspace(h1 - WRIST_BEZEL, h0 + WRIST_BEZEL, 21), indexing="ij")
    Ls = np.stack([S, H, np.full_like(S, WRIST_T + 0.012)], -1)
    Gs = F.world(Ls); Ns = F.axes(Ls)[..., 2, :]
    UVs = np.stack(np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 1, 21), indexing="ij")[::-1], -1)
    f = grid_faces(*Gs.shape[:2])
    tri = Gs.reshape(-1, 3)[f[0]]
    if np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ Ns.reshape(-1, 3)[f[0][0]] < 0:
        f = f[:, ::-1]
    m.add(Gs, Ns, UVs, f, "gear_wrist_screen")
    # side buttons on the thumb side
    for k in range(3):
        bent_box(m, F, (-WRIST_HALF_W - 0.03, hc - 0.9 + k * 0.9, WRIST_T * 0.5), (0.05, 0.24, 0.08), 0.03, "gear_hardware", n=4)
    # straps round the arm (their ends hidden under the housing) + a ladder-lock buckle underneath
    for hs_ in (h0 + 0.75, h1 - 0.75):
        th = WRIST_TURN + np.linspace(0.45, 2 * np.pi - 0.45, 90)
        hv = np.full_like(th, hs_)
        path = R.point(th, hv, off=strap_off)
        nrm = np.cos(th)[:, None] * R.d0 + np.sin(th)[:, None] * R.d1
        ribbon(m, path, nrm, 0.7, strap_t, "gear_webbing")
        tb = WRIST_TURN + np.pi
        nb = np.cos(tb) * R.d0 + np.sin(tb) * R.d1
        tg = -np.sin(tb) * R.d0 + np.cos(tb) * R.d1
        rounded_box(m, R.point(tb, hs_, off=strap_off + strap_t + 0.06), np.stack([tg, nb, ax]), (0.38, 0.06, 0.45), 0.04,
                    "gear_hardware", n=3)
    # light origin + aim point for the lua's projected light (shines out of the screen only), in the forearm bone's space
    c = F.world(np.array([0.0, hc, WRIST_T])); nc = F.axes(np.array([0.0, hc, WRIST_T]))[2]
    inv = np.linalg.inv(fo)
    names = ("wrist_screen_arc", "wrist_screen_arc_aim") if arc else ("wrist_screen", "wrist_screen_aim")
    body.attachments[:] = [a for a in body.attachments if a[0] not in names]
    for name, out in zip(names, (WRIST_LIGHT_OUT, WRIST_AIM_OUT)):
        body.attachments.append((name, "ValveBiped.Bip01_R_Forearm", (inv @ np.append(c + nc * out, 1.0))[:3]))
    return m, [("bone", 0, m.n, bi["ValveBiped.Bip01_R_Forearm"])], ["ValveBiped.Bip01_R_Forearm"]


# ======================================================================= patrol cap (bare head)
# Black patrol cap, worn with the helmet off (helmet bodygroup 1 = head_clone): fitted to the bare head, crown with
# near-vertical sides and a flat top (rounded edge), the fold-down earflap as a raised band round the sides and back with
# a crease seam, seams round the top and up the back, a short stiff bill sloping down at the front, rolled hem and a
# lining inside. Rigid on the head bone. Selected by the body model's "patrol cap" bodygroup (Jajoff's
# "helmet attachments II", renamed by tools/patch_bodygroups.py); the lua shows it only with the helmet off.
CAP_EDGE = (69.75, 69.35, 68.95)     # bottom edge height: front, sides, back (US Army fit: pulled down level, the bill
                                     # just above the eyebrows, covering the tattoo)
CAP_TOP = (72.85, 72.7)               # flat top height: front, back
CAP_CLR = 0.1                       # clearance over the head
CAP_TAPER = 0.07                    # crown narrows this fraction toward the top
CAP_BILL = 2.1                      # bill length at the centre (units)
CAP_BILL_SPAN = 72.0                # bill spans +-this many degrees round the front
CAP_BILL_DROP = 9.0                 # bill slope down from horizontal (degrees)
CAP_FLAP_H = 0.85                   # earflap fold band height above the edge
CAP_EMBLEM_Z = 71.75                # Republic emblem (gear_cap_emblem) centre height on the front of the crown
CAP_EMBLEM_W = 1.5                  # emblem size (units)
PACK_PATCH_W = 3.0                  # "THIS WE'LL DEFEND" patch (gear_patch_twd) diameter: assault pack's MOLLE face
PACK_PATCH_W_RUCK = 2.5             # ... and on the rucksack's front pocket flap (shorter)
CAP_TAPE_Z = 0.5                    # "RASCAL" name tape (gear_cap_tape) centre height above the back edge
CAP_TAPE_W = 2.6                    # name tape width (height = width / 4, the texture is 512x128)


def head_tris():
    M = mdlmesh.load(MDL, {"helmet": 1})
    return M["face"]["pos"].astype(np.float64)


def build_cap(body):
    T = head_tris()
    o = np.array([0.0, 0.4, 0.0]); up = np.array([0.0, 0.0, 1.0]); fwd = np.array([0.0, -1.0, 0.0])
    # radial map round the vertical axis (theta 0 = front, + toward the wearer's left, +x), hull per height
    R = body.radial(o, up, fwd, 64.0, 74.0, np.zeros(len(body.tris), bool), nth=360, nh=200, extra=T).wrapped()
    nth = 96
    th = np.linspace(-np.pi, np.pi, nth + 1)                         # seam at the back
    ef, es, eb = CAP_EDGE
    edge = np.where(np.cos(th) >= 0, es + (ef - es) * np.cos(th), es + (es - eb) * np.cos(th))
    top = CAP_TOP[1] + (CAP_TOP[0] - CAP_TOP[1]) * (1 + np.cos(th)) / 2
    rb = R.r(th, edge) + CAP_CLR
    # crown side: rows from the edge up to the top's rounded edge; radius >= head + clearance at every height
    n_side, n_arc, n_top, rc = 12, 6, 9, 0.28
    t = np.linspace(0, 1, n_side)
    Z = edge[:, None] + (top - rc - edge)[:, None] * t[None]
    Rs = rb[:, None] * (1 - CAP_TAPER * t[None])
    hz = np.stack([R.r(th, Z[:, j]) for j in range(n_side)], 1) + CAP_CLR
    Rs = np.maximum(Rs, hz)
    # earflap fold: raised band round the sides and back
    side = np.clip((np.abs(th) - np.radians(48)) / np.radians(12), 0, 1)
    bump = np.clip(1 - np.abs((Z - edge[:, None]) - CAP_FLAP_H / 2) / (CAP_FLAP_H / 2), 0, 1) ** 0.35
    Rs = Rs + 0.07 * side[:, None] * bump
    rt = Rs[:, -1]
    a = np.linspace(0, np.pi / 2, n_arc + 1)[1:]
    Ra = (rt - rc)[:, None] + rc * np.cos(a)[None]; Za = (top - rc)[:, None] + rc * np.sin(a)[None]
    s = np.linspace(1, 0, n_top + 1)[1:]
    Rt = (rt - rc)[:, None] * s[None]; Zt = np.repeat(top[:, None], n_top, 1)
    Rg = np.concatenate([Rs, Ra, Rt], 1); Zg = np.concatenate([Z, Za, Zt], 1)
    d = np.cos(th)[:, None, None] * R.d0 + np.sin(th)[:, None, None] * R.d1
    G = o + Rg[..., None] * d + Zg[..., None] * up
    m = Mesh()
    UV = arclen_uv(G, TILE_WEB, TILE_WEB)
    N = grid_normals(G)
    cen = np.array([0.0, 0.4, 70.0])
    if ((G - cen) * N).sum(-1).mean() < 0:
        N = -N
    f = grid_faces(*G.shape[:2])
    tri = G.reshape(-1, 3)[f[nth // 2 * (G.shape[1] - 1) + 3]]
    k = f[nth // 2 * (G.shape[1] - 1) + 3]
    if np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ N.reshape(-1, 3)[k[0]] < 0:
        f = f[:, ::-1]
    m.add(G, N, UV, f, "gear_cap")
    # lining: the side wall again, a little inside, facing in (seen from below)
    Gi = o + (Rs - 0.05)[..., None] * d + Z[..., None] * up
    Ni = -grid_normals(Gi)
    if ((Gi - cen) * Ni).sum(-1).mean() > 0:
        Ni = -Ni
    fi = grid_faces(*Gi.shape[:2])
    k = fi[nth // 2 * (n_side - 1) + 3]; tri = Gi.reshape(-1, 3)[k]
    if np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ Ni.reshape(-1, 3)[k[0]] < 0:
        fi = fi[:, ::-1]
    m.add(Gi, Ni, arclen_uv(Gi, TILE_WEB, TILE_WEB), fi, "gear_cap")
    # rolled hem round the edge, crease seam on top of the earflap, seam round the top edge and up the back
    hem = o + (rb - 0.02)[:, None] * d[:, 0] + edge[:, None] * up
    tube(m, hem[:-1], 0.05, "gear_cap", n=6, closed=True)
    sel = side > 0.5
    jz = np.clip(np.searchsorted(t, CAP_FLAP_H / np.maximum(top - rc - edge, 1e-3)), 1, n_side - 1)
    crease = np.array([G[i, jz[i]] + N[i, jz[i]] * 0.02 for i in range(nth + 1)])
    for seg in np.split(np.arange(nth + 1), np.where(np.diff(sel.astype(int)) != 0)[0] + 1):
        if sel[seg[0]] and len(seg) > 2:
            tube(m, crease[seg], 0.03, "gear_cap", n=5)
    j = n_side + n_arc // 2
    tube(m, G[:-1, j] + N[:-1, j] * 0.02, 0.03, "gear_cap", n=5, closed=True)
    back = G[0, :n_side + n_arc] + N[0, :n_side + n_arc] * 0.02
    tube(m, back, 0.03, "gear_cap", n=5)
    # bill: crescent off the front edge, sloping down, slight downward curve across
    span = np.radians(CAP_BILL_SPAN)
    tb = np.linspace(-span, span, 33)
    eb_ = np.interp(tb, th, edge); rbb = R.r(tb, eb_) + CAP_CLR
    L = CAP_BILL * np.clip(np.cos(tb / span * np.pi / 2), 0, 1) ** 0.6 + 0.05
    sv = np.linspace(0, 1, 9)
    db = np.cos(tb)[:, None] * R.d0 + np.sin(tb)[:, None] * R.d1
    drop = np.tan(np.radians(CAP_BILL_DROP))
    r_ = rbb[:, None] - 0.06 + L[:, None] * sv[None]
    z_ = eb_[:, None] - 0.04 - (L[:, None] * sv[None]) * drop - 0.12 * (L[:, None] * sv[None] / CAP_BILL) ** 2
    Gb = o + r_[..., None] * db[:, None] + z_[..., None] * up
    slab(m, Gb, up, 0.1, "gear_cap", "gear_cap", tile=(TILE_WEB, TILE_WEB))
    # stitching rows on the bill
    for k_ in (0.45, 0.75):
        p = o + (rbb - 0.06 + L * k_)[:, None] * db + (eb_ - 0.04 - L * k_ * drop - 0.12 * (L * k_ / CAP_BILL) ** 2 + 0.012)[:, None] * up
        tube(m, p, 0.018, "gear_cap", n=4)
    # Galactic Republic emblem in the armour's red, centred on the front of the crown (where the rank goes)
    Tc = tris_of(m)
    p0 = o + CAP_EMBLEM_Z * up
    c = p0 + R.d0 * ray_hits(Tc, p0, R.d0)[-1]
    surface_decal(m, Tc, c, R.d0, up, CAP_EMBLEM_W, CAP_EMBLEM_W, "gear_cap_emblem", 0.02)
    # "RASCAL" name tape centred on the back, its bottom just above the hem (lettering in the emblem's red)
    p0 = o + (eb + CAP_TAPE_Z) * up
    c = p0 - R.d0 * ray_hits(Tc, p0, -R.d0)[-1]
    surface_decal(m, Tc, c, -R.d0, up, CAP_TAPE_W, CAP_TAPE_W / 4, "gear_cap_tape", 0.02)
    hb = body.bone_index["ValveBiped.Bip01_Head1"]
    return m, [("bone", 0, m.n, hb)], ["ValveBiped.Bip01_Head1"]


# ======================================================================= beret (bare head)
# Black wool beret worn the regulation way: leather sweatband round the head, the stiffened front over the wearer's left
# eye carrying the flash (blue shield, yellow bend; gear_flash) with the unit crest pinned on it ("Wings of the Eagle";
# gear_pin), the crown pulled over to the right and draped down over the right ear, tie ends at the back.
# Rim/crown shape by azimuth (degrees, 0 = front, + = wearer's left): BERET_RIM = (azimuth, horizontal radius, height).
# Same selector as the patrol cap: the body's "headwear" bodygroup (2 = beret); hair hidden under it by the lua.
BERET_EDGE = (69.15, 69.2, 69.35)   # sweatband bottom: front, sides, back (worn low, straight across the forehead just
                                    # above the eyebrows, as in textures/reference/beret_style_ref.png)
BERET_BAND_H = 0.28                 # sweatband height: a thin black edge under the fold
BERET_RIM = [(0, 4.0, 71.2), (30, 3.85, 71.9), (60, 3.6, 72.0), (90, 3.4, 71.6), (135, 3.55, 71.0),
             (180, 3.95, 70.1), (225, 4.05, 68.4), (270, 3.85, 67.1), (305, 3.9, 67.3), (335, 4.1, 69.3)]
BERET_BULGE = [(0, 0.25), (30, 0.15), (60, 0.12), (90, 0.12), (135, 0.15), (180, 0.22), (225, 0.3), (270, 0.3),
               (305, 0.3), (335, 0.28)]
# direction the fabric runs over the rim fold, degrees from straight up (negative = turning in over the top; toward 90 =
# the drape's rounded lower lip, where the fabric comes out from the band and turns back up)
BERET_FOLD = [(0, 30), (30, 5), (60, -10), (90, -10), (135, 10), (180, 40), (225, 80), (270, 95), (305, 95),
              (335, 65)]
BERET_TOP = (0.4, 0.4, 73.6)         # crown centre (x, y, z): a tall full dome, highest toward the wearer's left
BERET_CREASE = 0.13                  # soft creases where the drape gathers (radial amplitude, right half of the crown)
BERET_FLASH_AT = (30.0, 70.75)       # flash centre: azimuth, height (bottom edge just above the sweatband)
BERET_FLASH_H = 2.0                  # flash height (units); the decal square is this size, the shield fills its width ~0.84
BERET_PIN_W = 1.2                    # crest pin width
BERET_CLR = 0.09


def periodic(keys, th_deg, smooth=6.0):
    """Smooth periodic interpolation of (azimuth, value) keys at th_deg (degrees)."""
    xs, ys = zip(*sorted((k % 360, v) for k, v in keys))
    fine = np.arange(0, 360, 1.0)
    v = np.interp(fine, xs, ys, period=360)
    k = np.arange(-int(3 * smooth), int(3 * smooth) + 1); g = np.exp(-0.5 * (k / smooth) ** 2); g /= g.sum()
    v = sum(w * np.roll(v, int(o)) for o, w in zip(k, g))
    return np.interp(np.asarray(th_deg) % 360, fine, v, period=360)


def bezier(P0, P1, P2, P3, t):
    t = t[None, :, None]
    return ((1 - t) ** 3 * P0[:, None] + 3 * (1 - t) ** 2 * t * P1[:, None] + 3 * (1 - t) * t ** 2 * P2[:, None]
            + t ** 3 * P3[:, None])


def pack_patch(m, F, N, j, lift, size=None):
    """The "THIS WE'LL DEFEND" patch (gear_patch_twd) on a pack pocket face: F, N = the pocket's front surface grid and
    normals (from pillow); centred across it at row j, projected onto that face only (so straps / MOLLE tacks under it
    don't dent it) and lifted `lift` off it, upright."""
    i = F.shape[0] // 2
    T = F.reshape(-1, 3)[grid_faces(*F.shape[:2])]
    surface_decal(m, T, F[i, j], N[i, j], np.array([0.0, 0.0, 1.0]), size or PACK_PATCH_W, size or PACK_PATCH_W,
                  "gear_patch_twd", lift)


def surface_decal(m, T, c, out, up, W, H, mat, lift, nu=15, nv=17):
    """Decal W x H (along the surface, roughly) projected onto triangles T along -out, centred on c."""
    out = out / np.linalg.norm(out); up = up - out * (up @ out); up /= np.linalg.norm(up)
    right = np.cross(up, out)
    hx, hy = W / 2, H / 2
    for _ in range(3):
        X, Y = np.meshgrid(np.linspace(-hx, hx, nu), np.linspace(hy, -hy, nv), indexing="ij")
        G = np.zeros(X.shape + (3,))
        for i in range(nu):
            for j in range(nv):
                q = c + right * X[i, j] + up * Y[i, j] + out * 3
                t = ray_hits(T, q, -out)
                G[i, j] = q - out * (t[0] if len(t) else 3)
        Lu = np.linalg.norm(np.diff(G[:, nv // 2], axis=0), axis=1).sum(); Lv = np.linalg.norm(np.diff(G[nu // 2], axis=0), axis=1).sum()
        hx *= W / Lu; hy *= H / Lv
    N = grid_normals(G)
    if (N.reshape(-1, 3) @ out).mean() < 0:
        N = -N
    G = G + N * lift
    UV = np.stack(np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij"), -1)
    f = grid_faces(nu, nv)
    tri = G.reshape(-1, 3)[f[0]]
    if np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ N.reshape(-1, 3)[f[0][0]] < 0:
        f = f[:, ::-1]
    m.add(G, N, UV, f, mat)


def oriented_add(m, G, N, UV, mat, center):
    if ((G - center) * N).sum(-1).mean() < 0:
        N = -N
    f = grid_faces(*G.shape[:2])
    k = f[len(f) // 2]; tri = G.reshape(-1, 3)[k]
    if np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ N.reshape(-1, 3)[k[0]] < 0:
        f = f[:, ::-1]
    m.add(G, N, UV, f, mat)


def build_beret(body):
    T = head_tris()
    o = np.array([0.0, 0.4, 0.0]); up = np.array([0.0, 0.0, 1.0]); fwd = np.array([0.0, -1.0, 0.0])
    R = body.radial(o, up, fwd, 64.0, 74.0, np.zeros(len(body.tris), bool), nth=360, nh=200, extra=T).wrapped()
    nth = 120
    th = np.linspace(-np.pi, np.pi, nth + 1); thd = np.degrees(th)
    d = np.cos(th)[:, None] * R.d0 + np.sin(th)[:, None] * R.d1
    ef, es, eb = BERET_EDGE
    edge = np.where(np.cos(th) >= 0, es + (ef - es) * np.cos(th), es + (es - eb) * np.cos(th))
    rb = R.r(th, edge + 0.2) + BERET_CLR + 0.05
    B = o + rb[:, None] * d + edge[:, None] * up + up * (BERET_BAND_H - 0.02)   # crown starts at the sweatband's top
    rho = periodic([(a, r) for a, r, _ in BERET_RIM], thd); h = periodic([(a, z) for a, _, z in BERET_RIM], thd)
    bulge = periodic(BERET_BULGE, thd)
    rim = o + rho[:, None] * d + h[:, None] * up
    C = np.array(BERET_TOP)
    # side: sweatband -> rim (rises along the head, then the fabric turns out to the rim fold)
    dh = h - B[:, 2]
    rise = np.where(dh >= 0, np.maximum(dh, 0.5), dh)[:, None]               # negative on the drape: hangs down the face
    P1 = B + up * 0.5 * rise + d * 0.05
    fold = np.radians(periodic(BERET_FOLD, thd))[:, None]
    tan = d * np.sin(fold) + up * np.cos(fold)                              # direction the fabric runs over the fold
    P2 = rim - tan * (0.45 + bulge[:, None]) + d * bulge[:, None]
    ns, nt = 14, 13
    S = bezier(B, P1, P2, rim, np.linspace(0, 1, ns))
    # top: rim fold -> crown centre
    # longer on the drape: a round, puffy fold. Where the rim hangs below the band, the outer layer turns up off the lip
    # and lies back along the side of the head instead of flaring out
    hang = np.clip((B[:, 2] - h) / 1.2, 0, 1)[:, None]
    run = tan * (1 - hang) + up * hang
    run /= np.linalg.norm(run, axis=1, keepdims=True)
    Q1 = rim + tan * 0.35 + run * (0.15 + 0.4 * np.clip(C[2] - rim[:, 2:3], 0, None))
    Q2 = C + (rim - C) * np.array([0.55, 0.55, 0.0]) + up * 0.05
    Cc = np.repeat(C[None], nth + 1, 0)
    Tp = bezier(rim, Q1, Q2, Cc, np.linspace(0, 1, nt))[:, 1:]
    G = np.concatenate([S, Tp], 1)
    # keep clear of the head: push points inside the head's hull out along the horizontal
    q = G - o; zz = q[..., 2]; hr = np.linalg.norm(q[..., :2], axis=-1)
    thq = np.arctan2(q @ R.d1, q @ R.d0)
    head_r = np.where(zz < 72.6, R.r(thq, np.clip(zz, 64, 74)), 0) + BERET_CLR
    hr2 = np.maximum(hr, head_r)
    G[..., :2] = o[:2] + q[..., :2] * (hr2 / np.maximum(hr, 1e-6))[..., None]
    # soft creases on the drape: a few uneven folds round the right half, strongest just above the lip, fading out
    # toward the band and over the top
    right = np.clip(-np.sin(th), 0, 1) ** 1.5                                # 1 at the wearer's right (-90 deg)
    wav = np.sin(5 * th + 0.7) * 0.6 + np.sin(9 * th + 2.1) * 0.4
    j = np.arange(G.shape[1]); jr = ns - 1                                   # rim row
    rows = np.exp(-((j - (jr + 1.5)) / 3.0) ** 2)
    G = G + d[:, None, :] * (BERET_CREASE * right * wav)[:, None, None] * rows[None, :, None]
    m = Mesh()
    cen = np.array([0.0, 0.4, 70.5])
    oriented_add(m, G, grid_normals(G), arclen_uv(G, TILE_WEB, TILE_WEB), "gear_beret", cen)
    # underside lining of the overhang: the side surface pulled in a little, facing in
    Gi = S[:, :ns - 1] - grid_normals(S)[:, :ns - 1] * 0.06
    Ni = grid_normals(Gi)
    if ((Gi - cen) * Ni).sum(-1).mean() > 0:
        Ni = -Ni
    f = grid_faces(*Gi.shape[:2]); k = f[len(f) // 2]; tri = Gi.reshape(-1, 3)[k]
    if np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ Ni.reshape(-1, 3)[k[0]] < 0:
        f = f[:, ::-1]
    m.add(Gi, Ni, arclen_uv(Gi, TILE_WEB, TILE_WEB), f, "gear_beret")
    # leather sweatband (u round the head, v across)
    band = np.stack([o + rb[:, None] * d + (edge[:, None] + BERET_BAND_H) * up, o + (rb - 0.02)[:, None] * d + edge[:, None] * up], 1)
    slab(m, band[:-1].reshape(nth, 2, 3), up * 0 + np.array([0, -1.0, 0]), 0.05, "gear_beret_band", "gear_beret_band",
         tile=(TILE_WEB, 0.4))
    # tie ends at the back, hanging from the band
    ib = np.argmin(np.abs(np.abs(th) - np.pi) + 0.0)
    for s_ in (-1, 1):
        a0 = o + (rb[ib] + 0.06) * d[ib] + (edge[ib] + 0.12) * up + np.array([0.12 * s_, 0, 0])
        path = np.array([a0 + np.array([0.15 * s_ * t, 0.1 * t, -1.0 * t]) for t in np.linspace(0, 1, 8)])
        ribbon(m, path, np.repeat(d[ib][None], 8, 0), 0.12, 0.03, "gear_beret_band", tile=TILE_WEB)
    # flash on the stiffened front-left, crest pin on the flash
    Tb, mn = tris_of(m), m.n
    fa, fz = BERET_FLASH_AT
    df = np.cos(np.radians(fa)) * R.d0 + np.sin(np.radians(fa)) * R.d1
    p0 = o + fz * up
    c = p0 + df * ray_hits(Tb, p0, df)[-1]
    surface_decal(m, Tb, c, df, up, BERET_FLASH_H, BERET_FLASH_H, "gear_flash", 0.03)
    surface_decal(m, Tb, c + up * 0.05, df, up, BERET_PIN_W, BERET_PIN_W, "gear_pin", 0.08, nu=9, nv=9)
    hb = body.bone_index["ValveBiped.Bip01_Head1"]
    return m, [("bone", 0, m.n, hb)], ["ValveBiped.Bip01_Head1"]


# Weathered, battle-damaged variants (gear_textures.weathered) for the plate carrier and the packs; the belt, holster
# and thigh pouch keep the clean textures. Fabric/webbing worn textures hold 2x2 / 2x1 tiles of the clean pattern
# (so the damage repeats half as often), hence the UV scale: material -> (u, v) scale.
WORN_UV = {"gear_ocp": (0.5, 0.5), "gear_ocp_molle": (0.5, 0.5), "gear_camo": (0.5, 0.5), "gear_molle": (0.5, 0.5),
           "gear_black": (0.5, 0.5), "gear_webbing": (0.5, 1.0), "gear_hardware": (1.0, 1.0)}


# ---------------------------------------------------------------- crossed kama straps (worn with the ARC equipment)
ARC_MDL = ROOT / "addon/models/signalshock/signalshock_arc.mdl"
KAMA_STRAP_W = 1.25                      # strap width
KAMA_STRAP_T = 0.12                      # thickness
KAMA_STRAP_TOP = (3.0, 44.8)            # (|x|, z): upper end, tucked under the belt beside the buckle
KAMA_STRAP_END = (5.7, 39.3)            # (|x|, z): lower end, behind the top of the opposite thigh's pouch (wide, shallow X)
# thigh pouches hanging from the straps' lower ends, one each side over the kama (user's reference image): a flapped
# upper box (two ridges on the flap) on a bigger lower box, painted the armour's red (gear_red_paint; black on skin 1)
KAMA_POUCH_X = 5.7                       # centre |x| (on the front-outside of the thigh, toward the side)
KAMA_POUCH_TOP = 39.8                    # top z
KAMA_POUCH_LOWER = (3.0, 2.7, 1.6)       # lower box: width, height, depth
KAMA_POUCH_UPPER = (2.7, 2.1, 1.35)     # upper (flapped) box: width, height, depth
KAMA_POUCH_THIGH = 0.15                  # how much the pouches (and the straps' lower ends) follow their thigh; the rest is
                                         # the pelvis, so both hang level whatever the stance (fully on the thighs they didn't)
KAMA_POUCH_TURN = 0.55                   # faces turned outward (x component of the facing, the rest -y)
KAMA_STRAP_LIFT = 0.14                   # the strap on top is lifted this much where they cross


def kama_points(body):
    """Surface the straps lie on: the ARC kama (bind pose) and the hips under its open front."""
    K = mdlmesh.load(ARC_MDL)["cama"]["pos"].reshape(-1, 3).astype(np.float64)
    return np.concatenate([K, cached(body, "hip_pts", hip_points)])


def front_surface(pts, x, z, r=0.7):
    """The frontmost surface point (the model faces -y) of pts at (x, z)."""
    sel = np.hypot(pts[:, 0] - x, pts[:, 2] - z) < r
    return np.array([x, pts[sel, 1].min(), z])


def kama_pouch(m, pts, side):
    """Two-tier box pouch on the front-outside of a thigh (side -1 = wearer's right, x < 0), its back against the
    frontmost kama / hip surface under its footprint."""
    out = np.array([side * KAMA_POUCH_TURN, -1.0, 0.0]); out /= np.linalg.norm(out)
    up = np.array([0.0, 0.0, 1.0])
    A = frame_at(np.zeros(3), out, up)                 # rows: width, outward, up
    wl, hl, dl = KAMA_POUCH_LOWER; wu, hu, du = KAMA_POUCH_UPPER
    H = hl + hu
    q = np.array([side * KAMA_POUCH_X, 0.0, KAMA_POUCH_TOP - H / 2])
    rel = pts - q
    # what's directly behind it: front-facing points within its width (in x) and height
    foot = (np.abs(rel[:, 0]) < wl / 2 + 0.15) & (np.abs(rel[:, 2]) < H / 2 + 0.15) & (pts[:, 1] < 0)
    # centre of the pouch's back plane: at its own x / height, the turned back plane just clear of everything behind it
    q = q + np.array([0.0, pts[foot, 1].min(), 0.0])
    back = q + out * ((pts[foot] - q) @ out).max() + out * 0.06
    zl = -H / 2 + hl / 2; zu = H / 2 - hu / 2           # box centres along up, relative to the middle
    rounded_box(m, back + out * dl / 2 + up * zl, A, (wl / 2, dl / 2, hl / 2), 0.14, "gear_red_paint", n=5)
    rounded_box(m, back + out * du / 2 + up * zu, A, (wu / 2, du / 2, hu / 2), 0.14, "gear_red_paint", n=5)
    # flap over the upper box's front, down from its top, with two raised ridges
    fh = hu * 0.62
    rounded_box(m, back + out * (du + 0.03) + up * (H / 2 - fh / 2 + 0.02), A, (wu / 2 + 0.04, 0.05, fh / 2), 0.04,
                "gear_red_paint", n=4)
    for dz in (0.16, -0.16):
        rounded_box(m, back + out * (du + 0.1) + up * (H / 2 - fh / 2 + dz), A, (0.42, 0.035, 0.05), 0.02,
                    "gear_red_paint", n=3)
    # seam ledge where the upper box sits on the lower
    rounded_box(m, back + out * (dl / 2) + up * (zl + hl / 2), A, (wl / 2 + 0.02, dl / 2 + 0.02, 0.04), 0.03,
                "gear_red_paint", n=3)


def build_kama_straps(body):
    """Two straps crossed in an X over the front of the ARC kama: each from under the belt at one hip down across
    the front, over the kama's open front, to the outside of the opposite thigh, with a metal buckle near the top.
    Pulled taut over the kama (taut_path); skinned to the pelvis down to the crossing, then fading onto the thigh
    whose kama panel its lower end lies on. The second strap is lifted where it crosses over the first."""
    m = Mesh()
    pts = cached(body, "kama_pts", kama_points)
    rigid = []
    for k, s in enumerate((-1, 1)):                    # s = side of the upper end (-1 = wearer's right hip)
        a = front_surface(pts, s * KAMA_STRAP_TOP[0], KAMA_STRAP_TOP[1])
        b = front_surface(pts, -s * KAMA_STRAP_END[0], KAMA_STRAP_END[1])
        P, N = taut_path(pts, a, b, np.array([0.0, -1.0, 0.0]), KAMA_STRAP_W / 2 + 0.2, n=60)
        P = P + N * 0.06
        if k == 1:                                     # over the first strap at the crossing (x = 0)
            P = P + N * (KAMA_STRAP_LIFT * np.exp(-(P[:, 0] / 1.6) ** 2))[:, None]
        n0 = m.n
        ribbon(m, P, N, KAMA_STRAP_W, KAMA_STRAP_T, "gear_webbing")
        i = int(0.2 * (len(P) - 1))                    # buckle near the top
        A = frame_at(P[i], N[i], up=P[i - 1] - P[i + 1])
        rounded_box(m, P[i] + N[i] * (KAMA_STRAP_T + 0.05), A, (KAMA_STRAP_W / 2 + 0.12, 0.05, 0.32), 0.05,
                    "gear_hardware", n=4)
        thigh = "ValveBiped.Bip01_L_Thigh" if s < 0 else "ValveBiped.Bip01_R_Thigh"
        mix = [("ValveBiped.Bip01_Pelvis", 1 - KAMA_POUCH_THIGH), (thigh, KAMA_POUCH_THIGH)]
        rigid.append(("mix", n0, m.n, mix))
        n0 = m.n
        kama_pouch(m, pts, -s)
        rigid.append(("mix", n0, m.n, mix))
    return m, rigid, ["ValveBiped.Bip01_Pelvis", "ValveBiped.Bip01_L_Thigh", "ValveBiped.Bip01_R_Thigh"]



def worn(fn):
    """Wrap a piece builder so its mesh uses the *_worn materials (a copy: builders may return cached meshes)."""
    def build(body):
        mesh, rigid, allowed = fn(body)
        out = Mesh()
        out.P, out.N, out.tris, out.n = list(mesh.P), list(mesh.N), list(mesh.tris), mesh.n
        out.UV = [uv * WORN_UV[m] if m in WORN_UV else uv for uv, m in zip(mesh.UV, mesh.chunk_mats)]
        out.chunk_mats = [m + "_worn" if m in WORN_UV else m for m in mesh.chunk_mats]
        out.mats = [m + "_worn" if m in WORN_UV else m for m in mesh.mats]
        return out, rigid, allowed
    build.__name__ = fn.__name__
    return build


# bodygroups of the gear model: name -> options (one SMD each, plus a blank option last).
# The backpack group is driven by the player model's own "backpack" bodygroup (tools/patch_bodygroups.py):
# 0 = rucksack, 1 = assault pack, 2 = none.
GROUPS = [("belt", [("belt", build_belt)]), ("vest", [("vest", worn(build_vest))]), ("holster", [("holster", build_holster)]),
          ("thighpouch", [("thighpouch", build_thigh_pouch)]),
          ("backpack", [("backpack", worn(build_backpack)), ("backpack_assault", worn(build_assault_pack))]),
          ("patch", [("patch", build_patch)]), ("wristpad", [("wristpad", build_wristpad), ("wristpad_arc", lambda b: build_wristpad(b, arc=True))]),
          ("headwear", [("cap", build_cap), ("beret", build_beret)]),
          ("kamastraps", [("kamastraps", build_kama_straps)])]
PIECES = [opts[0] for _, opts in GROUPS]          # default look (first option of each), used by the previews


JIGGLE_QC = """$jigglebone "{name}"
{{
	is_flexible
	{{
		length {length:.3f}
		tip_mass 0
		pitch_stiffness 55
		pitch_damping 4
		yaw_stiffness 55
		yaw_damping 4
		along_stiffness 100
		along_damping 0
		angle_constraint 28
	}}
}}"""


# skin families of the gear model (skin 0, skin 1); the skin-1 materials are referenced only through here
SKIN_FAMILIES = [("gear_wrist_screen", "gear_red_paint"), ("gear_wrist_screen_red", "gear_black")]


def write_qc(groups, jiggle=(), attachments=()):
    q = ['$modelname "signalshock/signalshock_gear.mdl"', '$cdmaterials "signalshock\\gear\\"',
         '$surfaceprop "cloth"', '$illumposition 0 0 40', '$ambientboost']
    for g, opts in groups:
        studios = "".join(f'\tstudio "{n}.smd"\n' for n in opts)
        q.append(f'$bodygroup "{g}"\n{{\n{studios}\tblank\n}}')
    # skin 1 (the body's black skin, passed on by the lua): the wrist computer's screen glows red
    # and the kama's thigh pouches go from the white skin's red paint back to black (the black skin keeps its black kit)
    q.append('$texturegroup "skinfamilies"\n{\n' + "".join(
        "\t{ " + " ".join(f'"{n}"' for n in fam) + " }\n" for fam in SKIN_FAMILIES) + "}")
    for jb in jiggle:                                  # dangling grenades: slight sway when walking/running
        q.append(JIGGLE_QC.format(name=jb["name"], length=jb["length"]))
    for name, bone, p in attachments:                  # light points for the lua (wrist screen)
        q.append(f'$attachment "{name}" "{bone}" {p[0]:.4f} {p[1]:.4f} {p[2]:.4f} rigid')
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
    groups = []
    used = {n for fam in SKIN_FAMILIES for n in fam}    # every material the compiled model references
    for g, opts in GROUPS:
        names = []
        for name, fn in opts:
            mesh, rigid, allowed = fn(body)
            used.update(mesh.mats)
            w, b = weights_for(body, mesh, rigid, allowed)
            write_smd(BUILD / f"{name}.smd", body, mesh, w, b)
            print(f"{name}: {mesh.n} verts, {len(mesh.mats)} tris")
            names.append(name)
        groups.append((g, names))
    write_skeleton_smd(BUILD / "skeleton.smd", body)
    write_qc(groups, body.jiggle, body.attachments)
    import gear_textures
    gear_textures.build(used=used)
    if "--no-compile" not in sys.argv:
        compile_model()


if __name__ == "__main__":
    main()
