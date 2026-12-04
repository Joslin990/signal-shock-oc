"""Minimal VTF 7.2 read/write for DXT1 textures (enough for the CGI clone packs).

read_vtf(path)  -> RGB numpy array (H, W, 3) uint8 of the largest mip
write_vtf(path, rgb, template_header) -> DXT1 VTF with full mip chain
"""
import struct
import numpy as np
from PIL import Image

FMT_DXT1 = 13
FMT_DXT5 = 15
FLAG_NOMIP = 0x100
FLAG_NOLOD = 0x200


# ---------------------------------------------------------------- decode
def _565_to_rgb(c):
    r = ((c >> 11) & 31).astype(np.uint32)
    g = ((c >> 5) & 63).astype(np.uint32)
    b = (c & 31).astype(np.uint32)
    return np.stack([(r * 527 + 23) >> 6, (g * 259 + 33) >> 6, (b * 527 + 23) >> 6], -1)


def decode_dxt1(data, w, h):
    bw, bh = max(1, w // 4), max(1, h // 4)
    blocks = np.frombuffer(data, dtype=np.uint8, count=bw * bh * 8).reshape(-1, 8)
    c0 = blocks[:, 0].astype(np.uint16) | (blocks[:, 1].astype(np.uint16) << 8)
    c1 = blocks[:, 2].astype(np.uint16) | (blocks[:, 3].astype(np.uint16) << 8)
    idx = (blocks[:, 4].astype(np.uint32) | (blocks[:, 5].astype(np.uint32) << 8)
           | (blocks[:, 6].astype(np.uint32) << 16) | (blocks[:, 7].astype(np.uint32) << 24))
    p0, p1 = _565_to_rgb(c0), _565_to_rgb(c1)
    four = (c0 > c1)[:, None]
    p2 = np.where(four, (2 * p0 + p1) // 3, (p0 + p1) // 2)
    p3 = np.where(four, (p0 + 2 * p1) // 3, 0)
    pal = np.stack([p0, p1, p2, p3], 1)  # (N,4,3)
    sel = (idx[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3  # (N,16)
    px = np.take_along_axis(pal, sel[:, :, None].astype(np.int64), 1)  # (N,16,3)
    img = px.reshape(bh, bw, 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 3)
    return img[:h, :w].astype(np.uint8)


def decode_dxt5(data, w, h):
    """DXT5 -> RGBA (H, W, 4) uint8: 8-byte interpolated alpha block + a DXT1-style colour block (always 4-colour)."""
    bw, bh = max(1, w // 4), max(1, h // 4)
    blocks = np.frombuffer(data, dtype=np.uint8, count=bw * bh * 16).reshape(-1, 16)
    a0, a1 = blocks[:, 0].astype(np.int32), blocks[:, 1].astype(np.int32)
    abits = np.zeros(len(blocks), np.uint64)
    for k in range(6):
        abits |= blocks[:, 2 + k].astype(np.uint64) << np.uint64(8 * k)
    k = np.arange(1, 7)
    eight = (a0 > a1)[:, None]
    mid8 = ((7 - k) * a0[:, None] + k * a1[:, None]) // 7
    k4 = np.arange(1, 5)
    mid6 = ((5 - k4) * a0[:, None] + k4 * a1[:, None]) // 5
    mid6 = np.concatenate([mid6, np.zeros_like(a0)[:, None], np.full_like(a0, 255)[:, None]], 1)
    apal = np.concatenate([a0[:, None], a1[:, None], np.where(eight, mid8, mid6)], 1)        # (N, 8)
    asel = ((abits[:, None] >> (np.uint64(3) * np.arange(16, dtype=np.uint64))) & np.uint64(7)).astype(np.int64)
    alpha = np.take_along_axis(apal, asel, 1)                                                  # (N, 16)
    cb = blocks[:, 8:16]
    c0 = cb[:, 0].astype(np.uint16) | (cb[:, 1].astype(np.uint16) << 8)
    c1 = cb[:, 2].astype(np.uint16) | (cb[:, 3].astype(np.uint16) << 8)
    idx = (cb[:, 4].astype(np.uint32) | (cb[:, 5].astype(np.uint32) << 8)
           | (cb[:, 6].astype(np.uint32) << 16) | (cb[:, 7].astype(np.uint32) << 24))
    p0, p1 = _565_to_rgb(c0), _565_to_rgb(c1)
    pal = np.stack([p0, p1, (2 * p0 + p1) // 3, (p0 + 2 * p1) // 3], 1)
    sel = (idx[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3
    px = np.take_along_axis(pal, sel[:, :, None].astype(np.int64), 1)
    px = np.concatenate([px, alpha[:, :, None]], -1)
    img = px.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)
    return img[:h, :w].astype(np.uint8)


def read_vtf_any(path):
    """Largest mip of a DXT1 (-> RGB) or DXT5 (-> RGBA) VTF, plus the header bytes."""
    b = open(path, "rb").read()
    fmt = struct.unpack_from("<i", b, 52)[0]
    if fmt == FMT_DXT1:
        return read_vtf(path)
    if fmt != FMT_DXT5:
        raise ValueError(f"{path}: format {fmt} not supported (DXT1/DXT5 only)")
    hdr_size = struct.unpack_from("<I", b, 12)[0]
    w, h = struct.unpack_from("<HH", b, 16)
    mips = b[56]
    lfmt = struct.unpack_from("<i", b, 57)[0]
    lw, lh = b[61], b[62]
    off = hdr_size
    if lfmt == FMT_DXT1 and lw and lh:
        off += max(1, lw // 4) * max(1, lh // 4) * 8
    for m in range(mips - 1, 0, -1):
        mw, mh = max(1, w >> m), max(1, h >> m)
        off += max(1, (mw + 3) // 4) * max(1, (mh + 3) // 4) * 16
    return decode_dxt5(b[off:], w, h), b[:hdr_size]


def read_vtf(path):
    b = open(path, "rb").read()
    if b[:4] != b"VTF\0":
        raise ValueError(f"{path}: not a VTF")
    hdr_size = struct.unpack_from("<I", b, 12)[0]
    w, h = struct.unpack_from("<HH", b, 16)
    fmt = struct.unpack_from("<i", b, 52)[0]
    mips = b[56]
    lfmt = struct.unpack_from("<i", b, 57)[0]
    lw, lh = b[61], b[62]
    if fmt != FMT_DXT1:
        raise ValueError(f"{path}: format {fmt} not supported (only DXT1)")
    off = hdr_size
    if lfmt == FMT_DXT1 and lw and lh:
        off += max(1, lw // 4) * max(1, lh // 4) * 8
    # mips stored smallest -> largest; skip to the largest
    for m in range(mips - 1, 0, -1):
        mw, mh = max(1, w >> m), max(1, h >> m)
        off += max(1, (mw + 3) // 4) * max(1, (mh + 3) // 4) * 8
    return decode_dxt1(b[off:], w, h), b[:hdr_size]


# ---------------------------------------------------------------- encode
def _rgb_to_565(c):
    c = np.clip(c, 0, 255).astype(np.uint32)
    return (((c[..., 0] * 31 + 127) // 255) << 11) | (((c[..., 1] * 63 + 127) // 255) << 5) | ((c[..., 2] * 31 + 127) // 255)


def encode_dxt1(img):
    h, w, _ = img.shape
    ph, pw = (h + 3) // 4 * 4, (w + 3) // 4 * 4
    if (ph, pw) != (h, w):
        img = np.pad(img, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
    bh, bw = ph // 4, pw // 4
    px = img.reshape(bh, 4, bw, 4, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 3).astype(np.float32)
    mn, mx = px.min(1), px.max(1)
    inset = (mx - mn) / 16.0
    mn, mx = mn + inset, mx - inset
    c0, c1 = _rgb_to_565(mx), _rgb_to_565(mn)
    # ensure c0 > c1 for 4-colour mode; equal -> solid block
    swap = c0 < c1
    c0, c1 = np.where(swap, c1, c0), np.where(swap, c0, c1)
    p0 = _565_to_rgb(c0.astype(np.uint16)).astype(np.float32)
    p1 = _565_to_rgb(c1.astype(np.uint16)).astype(np.float32)
    pal = np.stack([p0, p1, (2 * p0 + p1) / 3, (p0 + 2 * p1) / 3], 1)  # (N,4,3)
    d = ((px[:, :, None, :] - pal[:, None, :, :]) ** 2).sum(-1)  # (N,16,4)
    sel = d.argmin(-1).astype(np.uint32)
    sel = np.where((c0 == c1)[:, None], 0, sel)
    idx = (sel << (2 * np.arange(16, dtype=np.uint32))).sum(1).astype(np.uint32)
    out = np.empty((px.shape[0], 8), np.uint8)
    out[:, 0], out[:, 1] = c0 & 255, c0 >> 8
    out[:, 2], out[:, 3] = c1 & 255, c1 >> 8
    for k in range(4):
        out[:, 4 + k] = (idx >> (8 * k)) & 255
    return out.tobytes()


def write_vtf(path, rgb, template_header):
    h, w, _ = rgb.shape
    pil = Image.fromarray(rgb, "RGB")
    levels = []
    mw, mh = w, h
    while True:
        levels.append(np.asarray(pil.resize((mw, mh), Image.LANCZOS)) if (mw, mh) != (w, h) else rgb)
        if mw == 1 and mh == 1:
            break
        mw, mh = max(1, mw // 2), max(1, mh // 2)
    hdr = bytearray(template_header[:80].ljust(80, b"\0"))
    struct.pack_into("<4sII", hdr, 0, b"VTF\0", 7, 2)
    struct.pack_into("<I", hdr, 12, 80)
    struct.pack_into("<HH", hdr, 16, w, h)
    flags = struct.unpack_from("<I", hdr, 20)[0] & ~(FLAG_NOMIP | FLAG_NOLOD)
    struct.pack_into("<I", hdr, 20, flags)
    struct.pack_into("<HH", hdr, 24, 1, 0)
    avg = rgb.reshape(-1, 3).mean(0) / 255.0
    struct.pack_into("<fff", hdr, 32, *avg)
    struct.pack_into("<f", hdr, 48, 1.0)
    struct.pack_into("<i", hdr, 52, FMT_DXT1)
    hdr[56] = len(levels)
    struct.pack_into("<i", hdr, 57, FMT_DXT1)
    hdr[61], hdr[62] = 16, 16
    struct.pack_into("<H", hdr, 63, 1)
    low = encode_dxt1(np.asarray(pil.resize((16, 16), Image.LANCZOS)))
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(low)
        for lvl in reversed(levels):
            f.write(encode_dxt1(np.ascontiguousarray(lvl)))


FMT_BGRA8888 = 12
FLAG_EIGHTBITALPHA = 0x2000


def write_vtf_rgba(path, rgba, template_header):
    """Uncompressed BGRA8888 VTF with full mip chain and 8-bit alpha (for alpha-tested decals). No low-res image."""
    h, w, _ = rgba.shape
    pil = Image.fromarray(rgba, "RGBA")
    levels = []
    mw, mh = w, h
    while True:
        levels.append(np.asarray(pil.resize((mw, mh), Image.LANCZOS)) if (mw, mh) != (w, h) else rgba)
        if mw == 1 and mh == 1:
            break
        mw, mh = max(1, mw // 2), max(1, mh // 2)
    hdr = bytearray(template_header[:80].ljust(80, b"\0"))
    struct.pack_into("<4sII", hdr, 0, b"VTF\0", 7, 2)
    struct.pack_into("<I", hdr, 12, 80)
    struct.pack_into("<HH", hdr, 16, w, h)
    flags = (struct.unpack_from("<I", hdr, 20)[0] & ~(FLAG_NOMIP | FLAG_NOLOD)) | FLAG_EIGHTBITALPHA
    struct.pack_into("<I", hdr, 20, flags)
    struct.pack_into("<HH", hdr, 24, 1, 0)
    struct.pack_into("<fff", hdr, 32, *(rgba[..., :3].reshape(-1, 3).mean(0) / 255.0))
    struct.pack_into("<f", hdr, 48, 1.0)
    struct.pack_into("<i", hdr, 52, FMT_BGRA8888)
    hdr[56] = len(levels)
    struct.pack_into("<i", hdr, 57, -1)
    hdr[61], hdr[62] = 0, 0
    struct.pack_into("<H", hdr, 63, 1)
    with open(path, "wb") as f:
        f.write(hdr)
        for lvl in reversed(levels):
            f.write(np.ascontiguousarray(np.asarray(lvl)[..., [2, 1, 0, 3]]).tobytes())
