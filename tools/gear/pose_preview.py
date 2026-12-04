"""Render the body + gear skinned into a pose dumped from Gmod (bone matrices, entity-local), to check the fit in
the stance players actually see instead of the bind pose.

The dump comes from preview_addon (client/ss_preview.lua writes data/ss_preview/bones_idle.txt).
usage: python tools/gear/pose_preview.py out.png [yaws...]      (also writes out_sec.png: horizontal sections)
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import build_gear as BG  # noqa: E402
import mdlmesh, mdlskel, raster  # noqa: E401,E402

ROOT = HERE.parent.parent
DUMP = BG.GMOD / "garrysmod/data/ss_preview/bones_idle.txt"
A = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])           # model (VVD) space -> Gmod entity-local


def skin_matrices(body, dump=DUMP):
    pose = {}
    for line in open(dump):
        n, v = line.rstrip("\n").split("\t")
        M = np.eye(4); M[:3] = np.array(v.split(), float).reshape(3, 4)
        R = np.eye(4); R[:3, :3] = A.T
        pose[n] = R @ M                                       # back to model space
    S = np.repeat(np.eye(4)[None], len(body.bones), 0)
    for i, b in enumerate(body.bones):
        if b["name"] in pose:
            S[i] = pose[b["name"]] @ np.linalg.inv(b["world"])
    return S


def skin(P, w, b, S):
    Ph = np.concatenate([P, np.ones((len(P), 1))], 1)
    out = np.zeros_like(P)
    for k in range(w.shape[1]):
        out += w[:, k:k + 1] * np.einsum("nij,nj->ni", S[b[:, k]], Ph)[:, :3]
    return out


def posed_body(body, S):
    """Body meshes (mdlmesh dicts) with vertices skinned by the VVD weights."""
    M = mdlmesh.load(BG.MDL)
    key = {tuple(np.round(p, 3)): i for i, p in enumerate(body.vpos)}
    out = {}
    for name in ("armor", "suit", "helmet", "hvisor"):
        m = dict(M[name])
        P = m["pos"].reshape(-1, 3).astype(np.float64)
        idx = np.array([key.get(tuple(np.round(p, 3)), -1) for p in P])
        ok = idx >= 0
        Q = P.copy()
        Q[ok] = skin(P[ok], body.vw[idx[ok]], body.vb[idx[ok]], S)
        m["pos"] = Q.reshape(m["pos"].shape)
        out[name] = m
    return out


def posed_gear(body, S):
    tex = {f.stem: np.asarray(Image.open(f).convert("RGBA")).astype(float) for f in (ROOT / "textures/gear").glob("gear_*.png")}
    ocp = tex["gear_ocp"][..., :3]
    for k, t in tex.items():                         # alpha-tested decals: show them over the pouch fabric
        a = (t[..., 3:] >= 128) if ("decal" in k or "patch" in k) else 1.0
        if "patch" in k or "coruscant" in k:         # shoulder patch / emblem: over the armour's white
            bg = np.full(t.shape[:2] + (3,), 200.0)
        else:
            bg = np.tile(ocp, (t.shape[0] // ocp.shape[0] + 1, t.shape[1] // ocp.shape[1] + 1, 1))[:t.shape[0], :t.shape[1]]
        tex[k] = (t[..., :3] * a + bg * (1 - a)).astype(np.uint8)
    meshes, texs, tris = [], [], []
    for name, fn in BG.PIECES:
        res = fn(body)
        mesh = res[0]
        w, b = BG.weights_for(body, *res)
        if len(S) < len(body.all_bones()):             # jiggle bones (dangling grenades) rest relative to their parent
            S = np.concatenate([S, S[[jb["parent"] for jb in body.jiggle[len(S) - len(body.bones):]]]])
        P, N, UV, F, mats = mesh.arrays()
        Q = skin(P, w, b, S)
        mats = np.array(mats)
        tris.append(Q[F])
        for mt in np.unique(mats):
            f = F[mats == mt]
            # UV as written by write_smd (1 - v) and read back by studiomdl: v = 0 is the image top, like raster
            meshes.append({"pos": Q[f], "nrm": N[f], "uv": UV[f]}); texs.append(tex[mt])
    return meshes, texs, np.concatenate(tris)


def section_image(btris, gtris, zs, S=420, sc=None):
    sc = sc or S / 34
    cells = []
    for z in zs:
        im = Image.new("RGB", (S, S), (20, 20, 24)); d = ImageDraw.Draw(im)
        for tris, col in ((btris, (230, 230, 230)), (gtris, (240, 170, 60))):
            sel = (tris[..., 2].min(1) < z) & (tris[..., 2].max(1) > z)
            for t in tris[sel]:
                s = t[:, 2] - z; pts = []
                for i in range(3):
                    j = (i + 1) % 3
                    if (s[i] > 0) != (s[j] > 0):
                        pts.append(t[i] + (t[j] - t[i]) * (s[i] / (s[i] - s[j])))
                if len(pts) == 2:
                    d.line([(S / 2 + p[0] * sc, S / 2 + (p[1] - 1.5) * sc) for p in pts], fill=col, width=2)
        d.text((5, 5), f"z={z}  front=up", fill=(255, 255, 0))
        cells.append(np.asarray(im))
    h = len(cells) // 2
    return np.concatenate([np.concatenate(cells[:h], 1), np.concatenate(cells[h:], 1)], 0)


def sagittal_image(btris, gtris, xs, S=460, sc=None):
    """Vertical slices at x = const, seen from the model's right side (front = left, up = up)."""
    sc = sc or S / 30
    cells = []
    for x in xs:
        im = Image.new("RGB", (S, S), (20, 20, 24)); d = ImageDraw.Draw(im)
        for tris, col in ((btris, (230, 230, 230)), (gtris, (240, 170, 60))):
            sel = (tris[..., 0].min(1) < x) & (tris[..., 0].max(1) > x)
            for t in tris[sel]:
                s = t[:, 0] - x; pts = []
                for i in range(3):
                    j = (i + 1) % 3
                    if (s[i] > 0) != (s[j] > 0):
                        pts.append(t[i] + (t[j] - t[i]) * (s[i] / (s[i] - s[j])))
                if len(pts) == 2:
                    d.line([(S / 2 + (p[1] - 1.5) * sc, S / 2 - (p[2] - 52) * sc) for p in pts], fill=col, width=2)
        d.text((5, 5), f"x={x}  front=left", fill=(255, 255, 0))
        cells.append(np.asarray(im))
    return np.concatenate(cells, 1)


if __name__ == "__main__":
    out = Path(sys.argv[1]); yaws = [float(a) for a in sys.argv[2:]] or [0, 90, 150, 180]
    body = BG.Body()
    S = skin_matrices(body)
    Bm = posed_body(body, S)
    G, GT, gtris = posed_gear(body, S)
    ta = np.asarray(Image.open(ROOT / "textures/armor.png").convert("RGB"))
    th = np.asarray(Image.open(ROOT / "textures/helmet.png").convert("RGB"))
    meshes = [Bm["armor"], Bm["suit"], Bm["helmet"], Bm["hvisor"]] + G
    texs = [ta, None, th, np.full((4, 4, 3), 15, np.uint8)] + GT
    W, H = 700, 800
    ims = []
    for y in yaws:
        R = raster.look(y, 8)
        ims.append(raster.render(meshes, texs, R, W, H, center=np.array([0, 0, 51.0]) @ R.T, scale=W / 26))
    Image.fromarray(np.concatenate(ims, 1)).save(out)
    btris = np.concatenate([Bm["armor"]["pos"], Bm["suit"]["pos"]])
    Image.fromarray(section_image(btris, gtris, [46, 48, 50, 52, 54, 56, 58, 60])).save(out.with_name(out.stem + "_sec.png"))
    Image.fromarray(sagittal_image(btris, gtris, [0.0, 2.0, 3.7])).save(out.with_name(out.stem + "_sag.png"))
