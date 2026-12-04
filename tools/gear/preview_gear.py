"""Software render of the gear on the playermodel (bind pose): python tools/gear/preview_gear.py out.png [yaws...]"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import build_gear as BG, mdlmesh, raster  # noqa: E401

ROOT = HERE.parent.parent


def gear_meshes(body):
    tex = {f.stem: np.asarray(Image.open(f).convert("RGB")) for f in (ROOT / "textures/gear").glob("gear_*.png")}
    out = []
    for name, fn in BG.PIECES:
        m, _, _ = fn(body)
        P, N, UV, F, mats = m.arrays()
        mats = np.array(mats)
        for mt in np.unique(mats):
            f = F[mats == mt]
            out.append(({"pos": P[f], "nrm": N[f], "uv": UV[f] * [1, -1] + [0, 1]}, tex[mt]))
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]); yaws = [float(a) for a in sys.argv[2:]] or [0, 45, 90, 180]
    body = BG.Body()
    M = mdlmesh.load(BG.MDL)
    ta = np.asarray(Image.open(ROOT / "textures/armor.png").convert("RGB"))
    th = np.asarray(Image.open(ROOT / "textures/helmet.png").convert("RGB"))
    G = gear_meshes(body)
    meshes = [M["armor"], M["suit"], M["helmet"], M["hvisor"]] + [g for g, _ in G]
    texs = [ta, None, th, np.full((4, 4, 3), 15, np.uint8)] + [t for _, t in G]
    ims = [raster.render(meshes, texs, raster.look(y, 0), 900, 1100) for y in yaws]
    Image.fromarray(np.concatenate(ims, 1)).save(out)
