"""Tiny numpy triangle rasterizer: screen-space render + UV-space attribute baking."""
import numpy as np


def rasterize(xy, z, attrs, W, H, zbuf=None, out=None):
    """xy (N,3,2) pixel coords, z (N,3) depth (smaller = nearer) or None,
    attrs (N,3,K). Returns (out (H,W,K), mask (H,W) bool, zbuf)."""
    N, _, K = attrs.shape
    if out is None:
        out = np.zeros((H, W, K), np.float32)
    if zbuf is None:
        zbuf = np.full((H, W), np.inf, np.float32)
    mask = np.isfinite(zbuf) if z is not None else np.zeros((H, W), bool)
    for i in range(N):
        p = xy[i]
        x0, y0 = np.floor(p.min(0)).astype(int)
        x1, y1 = np.ceil(p.max(0)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, W - 1), min(y1, H - 1)
        if x1 < x0 or y1 < y0:
            continue
        (ax, ay), (bx, by), (cx, cy) = p
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den
        w1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den
        w2 = 1 - w0 - w1
        e = -1e-3
        inside = (w0 >= e) & (w1 >= e) & (w2 >= e)
        if not inside.any():
            continue
        sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        if z is not None:
            zz = w0 * z[i, 0] + w1 * z[i, 1] + w2 * z[i, 2]
            inside &= zz < zbuf[sl]
            zbuf[sl][inside] = zz[inside]
        a = attrs[i]
        val = w0[..., None] * a[0] + w1[..., None] * a[1] + w2[..., None] * a[2]
        out[sl][inside] = val[inside]
        mask[sl] |= inside
    return out, mask, zbuf


def bake_uv(mesh, size, outer_center=None):
    """Rasterize mesh in UV space -> (pos (S,S,3), nrm (S,S,3), mask). Dilates a few px to cover seams."""
    W = H = size
    xy = mesh["uv"] * np.array([W, H])
    attrs = np.concatenate([mesh["pos"], mesh["nrm"]], -1).astype(np.float32)
    # where several triangles share UV space (outer/inner shell), keep the outermost one
    centre = np.array([0.0, 0.11, 68.0]) if outer_center is None else np.asarray(outer_center)
    z = -np.linalg.norm(mesh["pos"] - centre, axis=-1)
    out, _, zb = rasterize(xy, z, attrs, W, H)
    mask = np.isfinite(zb)
    # dilate to fill seams
    for _ in range(4):
        m = mask.copy()
        acc = np.zeros_like(out); cnt = np.zeros((H, W), np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            sm = np.roll(np.roll(m, dy, 0), dx, 1)
            so = np.roll(np.roll(out, dy, 0), dx, 1)
            acc[sm & ~m] += so[sm & ~m]; cnt[sm & ~m] += 1
        fill = (cnt > 0) & ~m
        out[fill] = acc[fill] / cnt[fill][:, None]
        mask |= fill
    pos, nrm = out[..., :3], out[..., 3:]
    n = np.linalg.norm(nrm, axis=-1, keepdims=True); nrm = nrm / np.maximum(n, 1e-6)
    return pos, nrm, mask


def look(yaw_deg, pitch_deg=0):
    """Camera rotation: yaw around Z (0 = looking at the model's face from -Y), pitch up."""
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    # camera looks along +Y in model space at yaw 0 (model faces -Y)
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return Rx @ Rz  # world -> view ; view x=right, y=depth(+far), z=up


def render(meshes, textures, R, W=700, H=700, center=None, scale=None, light=(-0.3, -1.0, 0.6)):
    """meshes: list of mesh dicts; textures: list of (H,W,3) uint8 or None. Returns RGB uint8."""
    allp = np.concatenate([m["pos"].reshape(-1, 3) for m in meshes]) @ R.T
    if center is None:
        center = (allp.min(0) + allp.max(0)) / 2
    if scale is None:
        ext = (allp.max(0) - allp.min(0))
        scale = 0.9 * min(W / ext[0], H / ext[2])
    zbuf = np.full((H, W), np.inf, np.float32)
    img = np.zeros((H, W, 6), np.float32)
    for mi, m in enumerate(meshes):
        v = m["pos"] @ R.T - center
        xy = np.stack([W / 2 + v[..., 0] * scale, H / 2 - v[..., 2] * scale], -1)
        attrs = np.concatenate([m["uv"], m["nrm"] @ R.T, np.full(m["uv"].shape[:2] + (1,), mi + 1.0)], -1).astype(np.float32)
        img, _, zbuf = rasterize(xy, v[..., 1], attrs, W, H, zbuf, img)
    mask = np.isfinite(zbuf)
    out = np.full((H, W, 3), 34, np.float32)
    L = np.array(light, np.float32) @ R.T; L /= np.linalg.norm(L)
    shade = np.clip(np.abs((img[..., 2:5] * L).sum(-1)), 0, 1) * 0.65 + 0.35
    for mi, tex in enumerate(textures):
        sel = mask & (np.round(img[..., 5]) == mi + 1)
        if tex is None:
            col = np.full((sel.sum(), 3), 150, np.float32)
        else:
            th, tw, _ = tex.shape
            u = np.clip((img[..., 0][sel] % 1) * tw, 0, tw - 1).astype(int)
            vv = np.clip((img[..., 1][sel] % 1) * th, 0, th - 1).astype(int)
            col = tex[vv, u].astype(np.float32)
        out[sel] = col * shade[sel][:, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def render_buffers(meshes, R, W, H, center, scale):
    """Like render() but returns per-pixel model-space position + mesh id (for picking/projection)."""
    zbuf = np.full((H, W), np.inf, np.float32)
    img = np.zeros((H, W, 4), np.float32)
    for mi, m in enumerate(meshes):
        v = m["pos"] @ R.T - center
        xy = np.stack([W / 2 + v[..., 0] * scale, H / 2 - v[..., 2] * scale], -1)
        attrs = np.concatenate([m["pos"], np.full(m["pos"].shape[:2] + (1,), mi + 1.0)], -1).astype(np.float32)
        img, _, zbuf = rasterize(xy, v[..., 1], attrs, W, H, zbuf, img)
    return img, np.isfinite(zbuf)
