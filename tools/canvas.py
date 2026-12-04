"""Helmet design canvas (single wrap-around map).

x = azimuth around the head (0 deg = face, +-180 = back of head, + = viewer's right when facing the helmet)
y = elevation angle seen from the helmet centre (90 = top of dome, negative = chin/neck)
"""
import numpy as np

CENTER = np.array([0.0, 0.11, 68.0])
PX = 4.0                 # pixels per degree (both axes) at scale 1
EL_TOP, EL_BOT = 90.0, -52.0
W = int(360 * PX)        # 1440
H = int((EL_TOP - EL_BOT) * PX)  # 568


def az_el(p):
    d = p - CENTER
    az = np.degrees(np.arctan2(d[..., 0], -d[..., 1]))
    el = np.degrees(np.arctan2(d[..., 2], np.hypot(d[..., 0], d[..., 1])))
    return az, el


def xy(p, scale=1.0):
    az, el = az_el(p)
    return np.stack([(W / 2 + az * PX) * scale, (EL_TOP - el) * PX * scale], -1)


def px(az, el, scale=1.0):
    """degrees -> canvas pixel"""
    return ((W / 2 + az * PX) * scale, (EL_TOP - el) * PX * scale)


def depth(p):
    return -np.linalg.norm(p - CENTER, axis=-1)
