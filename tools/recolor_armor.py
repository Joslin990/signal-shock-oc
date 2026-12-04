"""Swap the 501st blue for shock-trooper red on the body textures (armor, pauldron).
Reads textures/original/<name>.png, writes textures/<name>.png"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RED = np.array([118, 20, 18], np.float32)  # slightly brighter than helmet red; body texture is darker overall

for name in sys.argv[1:] or ["armor", "pauldron"]:
    src = np.asarray(Image.open(ROOT / "textures/original" / f"{name}.png").convert("RGB")).astype(np.float32)
    r, g, b = src[..., 0], src[..., 1], src[..., 2]
    blue = np.clip((b - np.maximum(r, g) - 3) / 14, 0, 1)[..., None]
    lum = src @ np.array([0.3, 0.5, 0.2], np.float32)
    ref = np.median(lum[blue[..., 0] > 0.9]) if (blue > 0.9).any() else 60
    red = RED * np.clip(lum / ref, 0.2, 1.6)[..., None]
    out = src * (1 - blue) + red * blue
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(ROOT / "textures" / f"{name}.png")
    print(f"{name}: recoloured {(blue > 0.5).mean() * 100:.1f}% of pixels")
