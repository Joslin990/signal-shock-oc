"""Flip the commander's visor's vertex normals in signalshock.vvd (safe to re-run).

Jajoff's visor.smd (body bodygroup "helmet attachments I" = 1) comes with its normals turned the wrong way: in game
the plate never catches the sun and shows only the bluish sky ambient, dark grey-blue next to the white helmet
(seen with the model turned either way to the sun, with and without the bumpmap). Flipping its normals makes it light
like the helmet. Only the visor's 232 vertices are touched; the model's structure is unchanged.

Detects the stock state by the visor's topmost vertex: stock its normal points up (+z), fixed it points down.
reshape_helmet.py write rebuilds the .vvd from the original backup, so run this again after it.
usage: python tools/fix_visor_normals.py
"""
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MDL = ROOT / "addon/models/signalshock/signalshock.mdl"
VVD = MDL.with_suffix(".vvd")


def visor_range(m):
    cs = lambda o: m[o:m.index(b"\0", o)].decode()  # noqa: E731
    numbp, bpidx = struct.unpack_from("<ii", m, 232)
    for bp in range(numbp):
        bo = bpidx + bp * 16
        nameoff, nummodels, _, modelidx = struct.unpack_from("<iiii", m, bo)
        if cs(bo + nameoff) == "helmet attachments I":
            mo = bo + modelidx + 1 * 148
            assert cs(mo) == "visor.smd", cs(mo)
            _, _, numverts, vertexindex = struct.unpack_from("<iiii", m, mo + 72)
            return vertexindex // 48, numverts
    raise SystemExit("no 'helmet attachments I' bodygroup")


def main():
    m = MDL.read_bytes(); v = bytearray(VVD.read_bytes())
    start, n = visor_range(m)
    numfix, fixstart, vstart = struct.unpack_from("<iii", v, 48)
    idx = []
    for f in range(numfix):
        lod, src, cnt = struct.unpack_from("<iii", v, fixstart + f * 12)
        if lod >= 0:
            idx.extend(range(src, src + cnt))
    rec = [vstart + (idx[k] if numfix else k) * 48 for k in range(start, start + n)]
    top = max(rec, key=lambda o: struct.unpack_from("<f", v, o + 24)[0])        # highest vertex (pos z)
    if struct.unpack_from("<f", v, top + 36)[0] < 0:                             # its normal z
        print("visor normals already fixed")
        return
    for o in rec:
        nx, ny, nz = struct.unpack_from("<3f", v, o + 28)
        struct.pack_into("<3f", v, o + 28, -nx, -ny, -nz)
    VVD.write_bytes(v)
    print(f"flipped {n} visor normals in {VVD.name}")


if __name__ == "__main__":
    main()
