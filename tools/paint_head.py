"""Bare head (helmet bodygroup off): black hair and the "0312" tattoo.

- Hair styles (hair bodygroup 1-6, material `hair`): the stock texture is grey and tinted by player colour where its
  alpha is set; that region is turned near-black here (strand detail kept) and hair.vmt no longer tints, so every style
  is black whatever the player colour.
- Bald option (hair bodygroup 0): a black buzz cut painted on the scalp of the face texture (also under the styles).
- Tattoo: "0312" in blue-black ink on the forehead above the wearer's left eye (+x side).
Both are painted from each texel's 3D position (raster.bake_uv), so the hairline/tattoo are placed on the head itself.

Inputs: textures/original/face.png, hair.png (+ .hdr), extracted from Jajoff's cgishared VTFs on first run.
Outputs: textures/face.png, textures/hair.png -> python tools/build_textures.py
usage: python tools/paint_head.py
"""
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
import mdlmesh  # noqa: E402
import raster  # noqa: E402
import vtflib  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MDL = ROOT / "addon/models/signalshock/signalshock.mdl"
SHARED = ROOT / "_source_501st/materials/jajoff/sps/cgishared"
ORIG = ROOT / "textures/original"
HEAD_C = np.array([0.0, 0.5, 68.0])           # head centre (azimuth origin for the hairline)

# ---- hair colour
HAIR_RGB = np.array([17, 15, 14], float)       # buzz cut on the scalp
STRAND_GAIN = np.array([0.13, 0.12, 0.115])     # styles: grey strand texture * this (keeps highlights, near-black)

# ---- buzz-cut hairline: z (height) by azimuth round the head (degrees, 0 = front, 180 = back), mirrored left/right
HAIRLINE = [(0, 70.95), (40, 70.8), (65, 70.3), (85, 69.6), (100, 67.9), (108, 68.2), (116, 69.25), (121, 68.9),
            (128, 67.6), (145, 66.7), (180, 66.3)]
HAIRLINE_SOFT = 0.22                           # fade width at the hairline (units)

# ---- tattoo
TATTOO = "0312"
TATTOO_CX, TATTOO_CZ = 1.6, 69.9               # centre on the forehead, seen from the front (x: + = wearer's left)
TATTOO_W = 1.3                                 # width (units); height from the text's aspect
TATTOO_INK = np.array([0.16, 0.18, 0.25])      # ink: skin colour multiplied by this
TATTOO_OPACITY = 0.85
TATTOO_FONT = "C:/Windows/Fonts/bahnschrift.ttf"
FACE_SIZE = 2048                               # face texture is upscaled from the stock 1024 so the tattoo/hairline are crisp


def extract(name):
    """textures/original/<name>.png (RGBA) + .hdr from the stock VTF (once)."""
    png, hdr = ORIG / f"{name}.png", ORIG / f"{name}.hdr"
    if not png.exists():
        img, h = vtflib.read_vtf_any(SHARED / f"{name}.vtf")
        Image.fromarray(img).save(png)
        h = bytearray(h)
        struct.pack_into("<I", h, 20, struct.unpack_from("<I", h, 20)[0] & ~vtflib.FLAG_EIGHTBITALPHA)  # DXT1 out
        hdr.write_bytes(bytes(h))
    return np.asarray(Image.open(png).convert("RGBA")).astype(float)


def noise(rng, h, w, scale):
    n = Image.fromarray((rng.random((max(2, h // scale), max(2, w // scale))) * 255).astype(np.uint8))
    return np.asarray(n.resize((w, h), Image.BICUBIC), float) / 255


def hair_texture():
    src = extract("hair")
    rgb, a = src[..., :3], src[..., 3:] / 255
    grey = rgb.mean(-1, keepdims=True)
    dark = grey * STRAND_GAIN
    return rgb * (1 - a) + dark * a


def tattoo_canvas(px_per_unit=420):
    font = ImageFont.truetype(TATTOO_FONT, 200)
    try:
        font.set_variation_by_name("Bold")
    except Exception:
        pass
    l, t, r, b = font.getbbox(TATTOO)
    pad = 30
    im = Image.new("L", (r - l + 2 * pad, b - t + 2 * pad), 0)
    ImageDraw.Draw(im).text((pad - l, pad - t), TATTOO, font=font, fill=255)
    w = int(TATTOO_W * px_per_unit); h = int(im.height * w / im.width)
    im = im.resize((w, h), Image.LANCZOS).filter(ImageFilter.GaussianBlur(1.2))      # ink spreads a little
    return np.asarray(im, float) / 255, TATTOO_W, TATTOO_W * h / w


def face_texture():
    src = extract("face")
    rgb = np.asarray(Image.fromarray(src[..., :3].astype(np.uint8)).resize((FACE_SIZE, FACE_SIZE), Image.LANCZOS), float)
    S = rgb.shape[0]
    M = mdlmesh.load(MDL, {"helmet": 1})
    pos, nrm, mask = raster.bake_uv(M["face"], S, outer_center=HEAD_C)
    rng = np.random.default_rng(312)
    # buzz cut
    q = pos - HEAD_C
    az = np.degrees(np.abs(np.arctan2(q[..., 0], -q[..., 1])))
    ax_, az_ = zip(*HAIRLINE)
    zl = np.interp(az, ax_, az_) + (noise(rng, S, S, 6) - 0.5) * 0.16           # ragged hairline
    a = np.clip((pos[..., 2] - zl) / HAIRLINE_SOFT + 0.5, 0, 1) * mask
    stubble = 0.82 + 0.18 * rng.random((S, S))                                    # buzzed hairs: speckled cover
    shade = (rgb.mean(-1, keepdims=True) / 140) ** 0.5                            # keep the painted shading
    hair = HAIR_RGB * shade * (0.85 + 0.3 * noise(rng, S, S, 3)[..., None])
    k = (a * stubble)[..., None]
    rgb = rgb * (1 - k) + hair * k
    # tattoo: front projection onto the forehead
    T, tw, th = tattoo_canvas()
    u = (pos[..., 0] - (TATTOO_CX - tw / 2)) / tw
    v = ((TATTOO_CZ + th / 2) - pos[..., 2]) / th
    ok = mask & (u >= 0) & (u < 1) & (v >= 0) & (v < 1) & (nrm[..., 1] < -0.2) & (pos[..., 1] < 0)
    ti = np.zeros((S, S))
    ti[ok] = T[(v[ok] * T.shape[0]).astype(int), (u[ok] * T.shape[1]).astype(int)]
    ti *= TATTOO_OPACITY * (0.9 + 0.1 * noise(rng, S, S, 2))                       # slightly uneven, faded ink
    k = ti[..., None]
    rgb = rgb * (1 - k) + rgb * TATTOO_INK * k
    return rgb


def main():
    out = ROOT / "textures"
    Image.fromarray(np.clip(face_texture(), 0, 255).astype(np.uint8)).save(out / "face.png")
    Image.fromarray(np.clip(hair_texture(), 0, 255).astype(np.uint8)).save(out / "hair.png")
    print("wrote textures/face.png, textures/hair.png")


if __name__ == "__main__":
    main()
