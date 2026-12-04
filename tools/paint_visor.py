"""Commander's visor and sun visor (Jajoff's visor.smd / shade.smd) painted to match the helmet.

Parts (PARTS): "visor" = body bodygroup "helmet attachments I" 1, the commander's visor; "shade" = the sun visor, the
"headwear" bodygroup's option 1 shown with the helmet on (with the helmet off that option is the patrol cap and the lua
hides the shade). Both are painted the same way:

The visor is a plate hinged over the brow, right across the lower half of the skull painted on the dome. To keep the
skull in place it is painted with the helmet's own paint projected onto it: every visor texel takes the colour of the
helmet surface behind it, looked at from the front (front-facing texels) or radially from the helmet's centre (the
rest: the side wings reach past the helmet's outline), so seen from the front the skull, the red splatter and the white run straight across the visor as if it weren't there.
The stock texture's shading is kept faintly (its dark bevels and underside darken the paint); its black trim stripes
are dropped. Faces turned toward the helmet (the inside of the plate) are dark grey, like the stock underside.

The sun visor's stock texture is black with grey trim, so its shading isn't used (EDGE_DARK 0 for it).

Inputs:  textures/helmet.png (the finished helmet), the stock VTF (shading, header)
Output:  textures/<part>.png -> run tools/build_textures.py (<part>.vmt points at signalshock/<part>)
usage: python tools/paint_visor.py [visor|shade ...]     (default: both)
"""
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import mdlmesh  # noqa: E402
import raster  # noqa: E402
import vtflib  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MDL = ROOT / "addon/models/signalshock/signalshock.mdl"
SRC = ROOT / "_source_501st/materials/jajoff/sps"
# part: (bodygroups that show it, stock texture, stock shading strength EDGE_DARK)
PARTS = {"visor": ({"helmet attachments I": 1}, SRC / "cgi501/trooper/visor.vtf", 0.5),
         "shade": ({"headwear": 1}, SRC / "cgishared/shade.vtf", 0.0)}
ORIG = ROOT / "textures/original"
SIZE = 1024
PX = 160                     # projection buffer resolution (pixels per unit)
INSIDE_RGB = (46, 46, 48)    # plate's inner face (toward the helmet)


def stock(part):
    png, hdr = ORIG / f"{part}.png", ORIG / f"{part}.hdr"
    if not png.exists():
        img, h = vtflib.read_vtf_any(PARTS[part][1])
        Image.fromarray(img).save(png)
        h = bytearray(h)
        struct.pack_into("<I", h, 20, struct.unpack_from("<I", h, 20)[0] & ~vtflib.FLAG_EIGHTBITALPHA)  # DXT1 out
        hdr.write_bytes(bytes(h))
    return np.asarray(Image.open(png).convert("RGB")).astype(np.float32)


def projector(meshes, R):
    """Orthographic UV buffer of the helmet seen through rotation R (world -> view; view y = depth)."""
    allp = np.concatenate([m["pos"].reshape(-1, 3) for m in meshes]) @ R.T
    lo, hi = allp.min(0) - 0.5, allp.max(0) + 0.5
    W, H = int((hi[0] - lo[0]) * PX), int((hi[2] - lo[2]) * PX)
    zbuf = np.full((H, W), np.inf, np.float32); img = np.zeros((H, W, 2), np.float32)
    for m in meshes:
        v = m["pos"] @ R.T
        xy = np.stack([(v[..., 0] - lo[0]) * PX, (hi[2] - v[..., 2]) * PX], -1)
        img, _, zbuf = raster.rasterize(xy, v[..., 1], m["uv"].astype(np.float32), W, H, zbuf, img)
    hit = np.isfinite(zbuf)

    def sample(P, tex):
        v = P @ R.T
        x = np.clip(((v[:, 0] - lo[0]) * PX).astype(int), 0, W - 1)
        y = np.clip(((hi[2] - v[:, 2]) * PX).astype(int), 0, H - 1)
        uv = img[y, x]; ok = hit[y, x]
        th, tw = tex.shape[:2]
        col = tex[np.clip((uv[:, 1] % 1) * th, 0, th - 1).astype(int), np.clip((uv[:, 0] % 1) * tw, 0, tw - 1).astype(int)]
        return col.astype(np.float32), ok
    return sample


CENTRE = np.array([0.0, 0.5, 69.5])          # helmet centre for the radial projection


def radial(meshes):
    """UV buffer of the helmet in spherical coordinates round CENTRE (outermost surface per direction)."""
    W, H = 1440, 720
    zbuf = np.full((H, W), np.inf, np.float32); img = np.zeros((H, W, 2), np.float32)

    def sph(p):
        q = p - CENTRE
        az = np.arctan2(q[..., 0], -q[..., 1])                    # 0 = front
        el = np.arctan2(q[..., 2], np.linalg.norm(q[..., :2], axis=-1))
        return az, el, np.linalg.norm(q, axis=-1)
    for m in meshes:
        az, el, r = sph(m["pos"])
        keep = (az.max(1) - az.min(1)) < np.pi                     # drop triangles across the back seam
        xy = np.stack([(az + np.pi) / (2 * np.pi) * W, (np.pi / 2 - el) / np.pi * H], -1)[keep]
        img, _, zbuf = raster.rasterize(xy, -r[keep], m["uv"][keep].astype(np.float32), W, H, zbuf, img)

    def sample(P, tex):
        az, el, _ = sph(P)
        x = np.clip(((az + np.pi) / (2 * np.pi) * W).astype(int), 0, W - 1)
        y = np.clip(((np.pi / 2 - el) / np.pi * H).astype(int), 0, H - 1)
        uv = img[y, x]
        th, tw = tex.shape[:2]
        col = tex[np.clip((uv[:, 1] % 1) * th, 0, th - 1).astype(int), np.clip((uv[:, 0] % 1) * tw, 0, tw - 1).astype(int)]
        return col.astype(np.float32), np.isfinite(zbuf[y, x])
    return sample


def paint(part):
    groups, _, edge_dark = PARTS[part]
    M = mdlmesh.load(MDL, groups)
    # the projection below works with the stock normal direction (topmost vertex's normal up); fix_visor_normals.py
    # flips them in the model for the lighting, so turn them back here if it has run
    vp, vn = M[part]["pos"].reshape(-1, 3), M[part]["nrm"].reshape(-1, 3)
    if vn[np.argmax(vp[:, 2]), 2] < 0:
        M[part]["nrm"] = -M[part]["nrm"]
    helmet = [M["helmet"], M["hvisor"]]
    tex = np.asarray(Image.open(ROOT / "textures/helmet.png").convert("RGB"))
    base = stock(part)
    pos, nrm, mask = raster.bake_uv(M[part], SIZE, outer_center=np.array([0.0, 0.5, 69.5]))
    P, N = pos[mask], nrm[mask]
    # front-facing texels: the helmet straight behind them seen from the front (the skull lines up exactly);
    # everything else, and anything the front view misses: the helmet in the same direction from its centre
    R = raster.look(0, 0)
    fcol, fok = projector(helmet, R)(P, tex)
    rcol, rok = radial(helmet)(P, tex)
    wf = np.clip((-N[:, 1] - 0.35) / 0.4, 0, 1) * fok
    painted = fcol * wf[:, None] + rcol * (1 - wf)[:, None]
    out = np.zeros((SIZE, SIZE, 3), np.float32)
    idx = np.argwhere(mask)
    out[idx[:, 0], idx[:, 1]] = painted
    # stock shading: its bevels/underside are dark, the faces near-white; the trim stripes are ignored by taking the
    # brightest stock value nearby on the faces (the stripes are thin), so only broad darkening carries over
    lum = base @ np.array([0.3, 0.5, 0.2], np.float32) / 255
    from PIL import ImageFilter
    broad = np.asarray(Image.fromarray((lum * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))
                       .filter(ImageFilter.GaussianBlur(3)), np.float32) / 255
    k = np.clip(broad / 0.8, 0, 1.05)
    out *= (1 - edge_dark + edge_dark * k)[..., None]
    # inside of the plate (normal toward the helmet's centre): dark grey
    inward = np.zeros((SIZE, SIZE), bool)
    inward[mask] = ((P - CENTRE) * N).sum(-1) < 0
    out[inward] = np.array(INSIDE_RGB, np.float32) * (0.7 + 0.4 * k[inward])[:, None]
    out[~mask] = base[~mask] * 0.3
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(ROOT / f"textures/{part}.png")
    print(f"wrote textures/{part}.png; run tools/build_textures.py")


if __name__ == "__main__":
    for part in sys.argv[1:] or list(PARTS):
        paint(part)
