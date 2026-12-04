"""Helmet geometry edit to match helmet_ref.png: the skull's jaw plate.

In the reference the skull's jaw/teeth plate hangs ~12px (0.19 units) below the visor glass's top edge
at the centre of the visor (reference x 385..470, ~1.4 units wide); at the sides the glass top is
level with the model's. The model's glass top is straight, so the bottom of the teeth had nowhere to
go. This lowers the glass top edge at the centre and stretches the red frame band above it down to
meet it (both share that edge, so no gap opens). Symmetric, front of the helmet only.

The dome itself already matches the reference outline (within ~10px), so it is not changed.

Also removes the raised strip (crest) along the top of the dome: it is its own closed piece of mesh
(x +-0.53, y -3.3..3.9, above z 72) sitting on an intact shell, so its vertices are collapsed to one
point inside the head (zero-area triangles don't render). Re-run the helmet texture rebuild after,
since the shell texels it used to hide were never painted.

With REMOVE_BELT, also removes the stock belt from the body (see BELT_*), to be replaced by a custom one
(the tactical kit's battle belt); its band is kept and stretched to close the waist. The ARC model draws the belt
(with its box pouches) when the ARC gear is worn (setup_arc.py).

usage: python tools/reshape_helmet.py preview [out.png]
       python tools/reshape_helmet.py write      (backs up the original .vvd to _backup_model/ once,
                                                 and always rebuilds from that original;
                                                 run tools/fix_visor_normals.py again after)
"""
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import mdlmesh  # noqa: E402
import raster  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MDL = ROOT / "addon/models/signalshock/signalshock.mdl"
VVD = MDL.with_suffix(".vvd")
BACKUP = ROOT / "_backup_model"

GLASS_TOP_Z = 69.48      # visor glass top edge (model units)
BAND_TOP_Z = 70.0        # top of the frame band above the glass (the brow step is at 70.03)
GLASS_FADE = 0.5         # how far down into the glass the edit fades out
JAW_DROP = 0.19          # reference: jaw plate reaches 12px below the glass top at ~64 px/unit
JAW_HALF_W, JAW_FADE_W = 0.71, 0.35   # full drop for |x| < 0.71, fading out over the next 0.35
FRONT_Y = -2.5           # only the front of the helmet (model faces -y)


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def deform(V):
    x, y, z = V[..., 0], V[..., 1], V[..., 2]
    bx = smooth((JAW_HALF_W + JAW_FADE_W - np.abs(x)) / JAW_FADE_W)
    bz = np.where(z >= GLASS_TOP_Z,
                  np.clip((BAND_TOP_Z - z) / (BAND_TOP_Z - GLASS_TOP_Z), 0, 1),
                  np.clip((z - (GLASS_TOP_Z - GLASS_FADE)) / GLASS_FADE, 0, 1))
    by = smooth((FRONT_Y - y) / 0.5)
    out = V.copy()
    out[..., 2] = z - JAW_DROP * bx * bz * by
    return out


def _components(P):
    """Triangle -> connected-component id (triangles joined by shared vertex positions)."""
    _, vid = np.unique(P.reshape(-1, 3).round(4), axis=0, return_inverse=True)
    vid = vid.reshape(-1, 3)
    par = np.arange(vid.max() + 1)

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for t in vid:
        r = find(t[0])
        for b in t[1:]:
            par[find(b)] = r
    return np.array([find(t[0]) for t in vid])


def crest_positions():
    """Vertex positions (rounded) of the crest on top of the dome, from the original geometry."""
    for ext in (".mdl", ".dx90.vtx"):
        src = MDL.with_name(MDL.stem + ext)
        dst = BACKUP / src.name
        if not dst.exists():
            shutil.copyfile(src, dst)
    P = mdlmesh.load(BACKUP / MDL.name)["helmet"]["pos"]
    comp = _components(P)
    best = None
    for c in np.unique(comp):
        q = P[comp == c].reshape(-1, 3)
        lo, hi = q.min(0), q.max(0)
        if hi[0] < 0.6 and lo[0] > -0.6 and lo[2] > 71.5 and hi[1] - lo[1] > 5:
            best = q
    assert best is not None, "crest piece not found"
    return {tuple(v) for v in best.round(4)}


CREST_HIDE = (0.0, 0.3, 72.5)   # well inside the shell (dome top here is ~74.1)

# Body: the stock belt (band, pouches, back plate and its details) is removed for a custom one.
# Its UV islands are the armor islands lying entirely in this waist slab; they share edge positions with the
# torso, so vertices are matched by (position, uv) - seams between islands differ in uv.
REMOVE_BELT = True    # True: removed from the body (the ARC model draws it with the ARC gear, see setup_arc.py, so
                      # with the tactical kit's plate carrier there's no belt); False: the body wears it always
BELT_Z = (44.0, 49.5)
BELT_X = 7.2
BELT_HIDE = (0.0, 0.0, 47.0)
BAND_Z0, BAND_Z1 = (44.84, 48.79), (43.6, 50.4)   # the kept band is stretched from .. to (tucks under the plates)


def belt_keys():
    import uv_islands
    a = mdlmesh.load(BACKUP / MDL.name)["armor"]
    comp = uv_islands.islands(a)
    keys = set()
    n = 0
    islands = [k for k in range(comp.max() + 1)
               if (lambda q: q[:, 2].min() >= BELT_Z[0] and q[:, 2].max() <= BELT_Z[1] and np.abs(q[:, 0]).max() <= BELT_X)(a["pos"][comp == k].reshape(-1, 3))]
    # the band itself (largest island, a closed ring) stays: it fills the waist and is painted as white armor
    band = max(islands, key=lambda k: (comp == k).sum())
    global BAND_KEYS
    BAND_KEYS = {tuple(r) for r in np.concatenate([a["pos"][comp == band].reshape(-1, 3).round(4),
                                                    a["uv"][comp == band].reshape(-1, 2).round(5)], 1)}
    for k in islands:
        if k != band:
            q = a["pos"][comp == k].reshape(-1, 3)
            n += 1
            u = a["uv"][comp == k].reshape(-1, 2)
            keys |= {tuple(r) for r in np.concatenate([q.round(4), u.round(5)], 1)}
    print(f"belt: {n} uv islands")
    return keys


def vvd_arrays(buf):
    vstart = struct.unpack_from("<i", buf, 56)[0]
    tstart = struct.unpack_from("<i", buf, 60)[0]
    n = (tstart - vstart) // 48
    V = np.frombuffer(buf, np.float32, n * 12, vstart).reshape(n, 12).copy()
    T = np.frombuffer(buf, np.float32, n * 4, tstart).reshape(n, 4).copy()
    return vstart, tstart, V, T


def apply_to_vvd(buf):
    vstart, tstart, V, T = vvd_arrays(buf)
    p0 = V[:, 4:7].astype(np.float64)
    p1 = deform(p0)
    sel = np.linalg.norm(p1 - p0, axis=1) > 1e-6
    eps = 1e-4
    q0, q1 = p0[sel], p1[sel]
    Jc = np.stack([(deform(q0 + np.eye(3)[k] * eps) - q1) / eps for k in range(3)], -1)   # d p1 / d p0
    n1 = np.einsum("nji,nj->ni", np.linalg.inv(Jc), V[sel, 7:10].astype(np.float64))     # J^-T n
    n1 /= np.linalg.norm(n1, axis=1, keepdims=True)
    t1 = np.einsum("nij,nj->ni", Jc, T[sel, :3].astype(np.float64))
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    V[sel, 4:7] = q1; V[sel, 7:10] = n1; T[sel, :3] = t1
    crest = crest_positions()
    hide = np.array([tuple(v) in crest for v in V[:, 4:7].round(4)])
    V[hide, 4:7] = CREST_HIDE
    print(f"collapsed {hide.sum()} crest vertices")
    if not REMOVE_BELT:
        print("stock belt kept (REMOVE_BELT = False)")
        return finish(buf, vstart, tstart, V, T, q0, q1, sel)
    belt = belt_keys()
    key = np.concatenate([V[:, 4:7].round(4), V[:, 10:12].round(5)], 1)
    hide = np.array([tuple(r) in belt for r in key])
    V[hide, 4:7] = BELT_HIDE
    print(f"collapsed {hide.sum()} belt vertices")
    stretch = np.array([tuple(r) in BAND_KEYS for r in key])
    z = V[stretch, 6]
    V[stretch, 6] = BAND_Z1[0] + (z - BAND_Z0[0]) / (BAND_Z0[1] - BAND_Z0[0]) * (BAND_Z1[1] - BAND_Z1[0])
    print(f"stretched {stretch.sum()} waist band vertices")
    return finish(buf, vstart, tstart, V, T, q0, q1, sel)


def finish(buf, vstart, tstart, V, T, q0, q1, sel):
    out = bytearray(buf)
    out[vstart:vstart + V.nbytes] = V.astype(np.float32).tobytes()
    out[tstart:tstart + T.nbytes] = T.astype(np.float32).tobytes()
    d = np.linalg.norm(q1 - q0, axis=1)
    print(f"moved {sel.sum()} vertices (max {d.max():.3f} units)")
    return bytes(out)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "preview"
    if mode == "write":
        BACKUP.mkdir(exist_ok=True)
        bak = BACKUP / VVD.name
        if not bak.exists():
            shutil.copyfile(VVD, bak)
            print("backed up original ->", bak)
        VVD.write_bytes(apply_to_vvd(bak.read_bytes()))
        print("wrote", VVD)
        return
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "reshape_preview.png"
    M = mdlmesh.load(MDL)
    tex = np.asarray(Image.open(ROOT / "textures/helmet.png").convert("RGB"))
    dark = np.full((4, 4, 3), 15, np.uint8)
    rows = []
    for f in (lambda p: p, deform):
        h = dict(M["helmet"], pos=f(M["helmet"]["pos"])); hv = dict(M["hvisor"], pos=f(M["hvisor"]["pos"]))
        R = raster.look(0, 5)
        im = raster.render([h, hv], [tex, dark], R, 900, 900)
        rows.append(im[150:520, 180:720])
    Image.fromarray(np.concatenate(rows, 0)).save(out)
    print("preview ->", out)


if __name__ == "__main__":
    main()
