"""Render the stock helmet through the fitted reference camera and blend it with the reference."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from PIL import Image, ImageDraw
import mdlmesh, raster, project_ref as PR, canvas as C
ROOT = Path(__file__).resolve().parent.parent
cam = np.load(ROOT / "textures/reference/proj_camera.npz")
P = cam["P"]; tps = (cam["src"], cam["W"])
ref = Image.open(PR.REF).convert("RGB"); RW, RH = ref.size
M = mdlmesh.load(ROOT / "addon/models/signalshock/signalshock.mdl"); h = M["helmet"]
tex = np.asarray(Image.open(ROOT / (sys.argv[1] if len(sys.argv) > 1 else "textures/original/helmet.png")).convert("RGB"))
use_tps = "--tps" in sys.argv
xy = PR.project(P, h["pos"])[0]
if use_tps: xy = PR.tps_apply(tps, xy)
z = PR.project(P, h["pos"])[1]
out, mask, _ = raster.rasterize(xy.astype(np.float64), z, h["uv"].astype(np.float32), RW, RH)
img = np.asarray(ref).astype(np.float32).copy()
u = np.clip(out[..., 0] * 1024, 0, 1023).astype(int); v = np.clip(out[..., 1] * 1024, 0, 1023).astype(int)
rend = np.zeros_like(img); rend[mask] = tex[v[mask], u[mask]]
blend = img.copy(); blend[mask] = img[mask] * 0.5 + rend[mask] * 0.5
side = np.concatenate([img, np.where(mask[..., None], rend, 34), blend], 1)
im = Image.fromarray(side.astype(np.uint8)); d = ImageDraw.Draw(im)
for k in range(3):
    for (_, (lx, ly)) in PR.LANDMARKS:
        d.ellipse([k * RW + lx - 3, ly - 3, k * RW + lx + 3, ly + 3], outline=(255, 255, 0))
im.save(ROOT / "textures/reference/compare.png")
