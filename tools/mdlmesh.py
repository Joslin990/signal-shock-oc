"""Read triangles (position, normal, uv) per material from a Source MDL/VVD/VTX set (LOD0, body 0)."""
import struct
from pathlib import Path

import numpy as np


def _cstr(b, off):
    e = b.index(b"\0", off)
    return b[off:e].decode("latin-1")


def load(mdl_path, bodygroups=None):
    """Return dict material_name -> dict(pos (N,3,3), nrm (N,3,3), uv (N,3,2)).

    bodygroups: optional {bodypart_name: model_index}; default model 0 for each.
    """
    mdl_path = Path(mdl_path)
    base = str(mdl_path)[:-4]
    m = open(mdl_path, "rb").read()
    vvd = open(base + ".vvd", "rb").read()
    vtx = open(base + ".dx90.vtx", "rb").read()

    # ---- textures
    numtex, texidx = struct.unpack_from("<ii", m, 204)
    textures = []
    for t in range(numtex):
        o = texidx + t * 64
        textures.append(_cstr(m, o + struct.unpack_from("<i", m, o)[0]))
    # ---- VVD vertices (apply fixups for LOD0)
    numlods = struct.unpack_from("<i", vvd, 12)[0]
    numfix, fixstart, vstart = struct.unpack_from("<iii", vvd, 48)
    nverts0 = struct.unpack_from("<i", vvd, 16)[0]
    tstart = struct.unpack_from("<i", vvd, 60)[0]
    end = tstart if tstart > vstart else len(vvd)
    nall = (end - vstart) // 48
    allv = np.frombuffer(vvd, dtype=np.float32, count=nall * 12, offset=vstart).reshape(nall, 12)
    if numfix:
        idx = []
        for f in range(numfix):
            lod, src, cnt = struct.unpack_from("<iii", vvd, fixstart + f * 12)
            if lod >= 0:
                idx.extend(range(src, src + cnt))
        verts = allv[np.array(idx)]
    else:
        verts = allv[:nverts0]
    pos, nrm, uv = verts[:, 4:7], verts[:, 7:10], verts[:, 10:12]

    # ---- VTX header
    numbp_vtx, bpoff_vtx = struct.unpack_from("<ii", vtx, 28)
    numbp, bpidx = struct.unpack_from("<ii", m, 232)
    # detect strip group header size (25 or 33)
    out = {}
    for bp in range(numbp):
        bo = bpidx + bp * 16
        nameoff, nummodels, _base, modelidx = struct.unpack_from("<iiii", m, bo)
        bpname = _cstr(m, bo + nameoff)
        choose = (bodygroups or {}).get(bpname, 0)
        vb = bpoff_vtx + bp * 8
        vnm, vmo = struct.unpack_from("<ii", vtx, vb)
        for mi in range(nummodels):
            if mi != choose:
                continue
            mo = bo + modelidx + mi * 148
            nummeshes, meshidx, numverts, vertexindex = struct.unpack_from("<iiii", m, mo + 72)
            mstart = vertexindex // 48
            vmod = vb + vmo + mi * 8
            nlods, lodoff = struct.unpack_from("<ii", vtx, vmod)
            vlod = vmod + lodoff
            vnmesh, vmeshoff = struct.unpack_from("<ii", vtx, vlod)
            for me in range(nummeshes):
                meo = mo + meshidx + me * 116
                mat, _mi, mnv, voff = struct.unpack_from("<iiii", m, meo)
                vmesh = vlod + vmeshoff + me * 9
                nsg, sgoff = struct.unpack_from("<ii", vtx, vmesh)
                tris = []
                sgsize = None
                for sg in range(nsg):
                    for size in ((25, 33) if sgsize is None else (sgsize,)):
                        so = vmesh + sgoff + sg * size
                        nv, vo, ni, io, ns, sto = struct.unpack_from("<iiiiii", vtx, so)
                        if 0 <= nv < 1 << 20 and 0 <= ni < 1 << 22 and so + io + ni * 2 <= len(vtx):
                            sgsize = size
                            break
                    vids = np.array([struct.unpack_from("<H", vtx, so + vo + k * 9 + 4)[0] for k in range(nv)], np.int64)
                    ind = np.frombuffer(vtx, dtype=np.uint16, count=ni, offset=so + io).astype(np.int64)
                    tris.append(vids[ind] + voff + mstart)
                if not tris:
                    continue
                t = np.concatenate(tris).reshape(-1, 3)
                name = textures[mat].lower()
                d = out.setdefault(name, {"pos": [], "nrm": [], "uv": [], "part": []})
                d["pos"].append(pos[t]); d["nrm"].append(nrm[t]); d["uv"].append(uv[t])
                d["part"].append(np.full(len(t), bp))
    for k, d in out.items():
        for f in ("pos", "nrm", "uv", "part"):
            d[f] = np.concatenate(d[f])
    return out


if __name__ == "__main__":
    import sys
    r = load(sys.argv[1])
    for k, d in r.items():
        p = d["pos"].reshape(-1, 3)
        print(f"{k:18s} tris={len(d['pos']):6d} min={p.min(0).round(1)} max={p.max(0).round(1)} uv={d['uv'].min().round(2)}..{d['uv'].max().round(2)}")
