"""Skeleton (bind pose) and per-vertex bone weights of a Source MDL/VVD (v48/49)."""
import struct
from pathlib import Path

import numpy as np


def _cstr(b, off):
    e = b.index(b"\0", off)
    return b[off:e].decode("latin-1")


def euler_to_matrix(r):
    """Source RadianEuler (x, y, z) -> 3x3 rotation (AngleMatrix convention: R = Rz * Ry * Rx)."""
    x, y, z = r
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def bones(mdl_path):
    """List of dicts: name, parent, pos (local), rot (local RadianEuler), pose_to_bone (3x4), world (4x4)."""
    m = Path(mdl_path).read_bytes()
    numbones, boneidx = struct.unpack_from("<ii", m, 156)
    out = []
    for i in range(numbones):
        o = boneidx + i * 216
        name = _cstr(m, o + struct.unpack_from("<i", m, o)[0])
        parent = struct.unpack_from("<i", m, o + 4)[0]
        pos = np.array(struct.unpack_from("<3f", m, o + 32))
        rot = np.array(struct.unpack_from("<3f", m, o + 60))
        p2b = np.array(struct.unpack_from("<12f", m, o + 96)).reshape(3, 4)
        out.append(dict(name=name, parent=parent, pos=pos, rot=rot, pose_to_bone=p2b))
    for b in out:
        L = np.eye(4); L[:3, :3] = euler_to_matrix(b["rot"]); L[:3, 3] = b["pos"]
        b["world"] = (out[b["parent"]]["world"] @ L) if b["parent"] >= 0 else L
    return out


def vertex_weights(vvd_path):
    """(N,3) positions, (N,3) weights, (N,3) bone ids, (N,) num bones - for all LOD0 vertices."""
    v = Path(vvd_path).read_bytes()
    vstart, tstart = struct.unpack_from("<ii", v, 56), None
    vstart = struct.unpack_from("<i", v, 56)[0]
    tstart = struct.unpack_from("<i", v, 60)[0]
    n = (tstart - vstart) // 48
    raw = np.frombuffer(v, np.uint8, n * 48, vstart).reshape(n, 48)
    w = raw[:, 0:12].copy().view(np.float32).reshape(n, 3)
    b = raw[:, 12:15].astype(int)
    nb = raw[:, 15].astype(int)
    pos = raw[:, 16:28].copy().view(np.float32).reshape(n, 3)
    return pos, w, b, nb
