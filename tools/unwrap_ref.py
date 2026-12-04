"""Render the stock helmet texture into the design canvas with a degree grid (reference for drawing)."""
import sys; sys.path.insert(0, __import__("os").path.dirname(__file__))
import numpy as np
from PIL import Image, ImageDraw
import mdlmesh, raster, canvas as C

def unwrap(h, tex):
    xy = C.xy(h["pos"]); span = xy[..., 0].max(1) - xy[..., 0].min(1)
    keep = span < 300
    out, mask, _ = raster.rasterize(xy[keep], C.depth(h["pos"])[keep], h["uv"][keep].astype(np.float32), C.W, C.H)
    img = np.full((C.H, C.W, 3), 40, np.float32)
    th, tw, _ = tex.shape
    u = np.clip(out[..., 0] * tw, 0, tw - 1).astype(int); v = np.clip(out[..., 1] * th, 0, th - 1).astype(int)
    img[mask] = tex[v[mask], u[mask]]
    return Image.fromarray(img.astype(np.uint8))

if __name__ == "__main__":
    M = mdlmesh.load(sys.argv[1]); tex = np.asarray(Image.open(sys.argv[2]).convert("RGB"))
    im = unwrap(M["helmet"], tex); d = ImageDraw.Draw(im)
    for a in range(-180, 181, 15):
        x, _ = C.px(a, 0); d.line([(x, 0), (x, C.H)], fill=(255, 200, 0) if a % 45 == 0 else (120, 100, 0)); d.text((x + 2, 2), str(a), fill=(255, 200, 0))
    for e in range(-50, 91, 10):
        _, y = C.px(0, e); d.line([(0, y), (C.W, y)], fill=(0, 200, 255)); d.text((2, y + 1), str(e), fill=(0, 200, 255))
    im.save(sys.argv[3])
