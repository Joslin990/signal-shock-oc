"""Make body textures plain white: removes the 501st blue from textures/original/<name>.png -> textures/<name>.png"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
WHITE = np.array([222, 220, 214], np.float32)

for name in sys.argv[1:] or ["armor", "pauldron"]:
    src = np.asarray(Image.open(ROOT / "textures/original" / f"{name}.png").convert("RGB")).astype(np.float32)
    r, g, b = src[..., 0], src[..., 1], src[..., 2]
    blue = np.clip((b - np.maximum(r, g) - 3) / 14, 0, 1)[..., None]
    lum = src @ np.array([0.3, 0.5, 0.2], np.float32)
    blue_lum = np.median(lum[blue[..., 0] > 0.9])
    white_lum = np.median(lum[(blue[..., 0] == 0) & (lum > 150)])
    detail = np.clip(lum / blue_lum, 0.2, 1.6)[..., None]
    whitened = WHITE * (white_lum / WHITE.mean()) * np.clip(0.75 + 0.25 * detail, 0.55, 1.12)
    out = src * (1 - blue) + whitened * blue
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(ROOT / "textures" / f"{name}.png")
    print(f"{name}: whitened {(blue > 0.5).mean() * 100:.1f}% of pixels")
