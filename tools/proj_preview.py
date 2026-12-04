import sys; sys.path.insert(0, __import__("os").path.dirname(__file__))
import numpy as np
from PIL import Image
import mdlmesh, raster
M = mdlmesh.load("addon/models/signalshock/signalshock.mdl")
col = np.asarray(Image.open("textures/reference/proj_color.png").convert("RGB")).astype(np.float32)
w = np.asarray(Image.open("textures/reference/proj_weight.png")).astype(np.float32)[..., None] / 255
tex = (col * w + np.array([0, 255, 0]) * (1 - w)).astype(np.uint8)
v = [raster.render([M["helmet"]], [tex], raster.look(y, p), 420, 420) for y, p in [(16, 3), (0, 5), (60, 5)]]
Image.fromarray(np.concatenate(v, 1)).save(sys.argv[1])
