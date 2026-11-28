#!/usr/bin/env python3
"""
F1 PS4 Texture Studio (core: texarray_export.py / gnf_mips.py)
texarray_export.py - Export the slices of PS4 (Orbis/GNM) texture arrays from F1 2020
(*.texarray / *.texarrayvramNNN.image / *.texarraytempNNN.image / *.sampler).

A texture array is stored as several small files plus one big GNF:
    xxx.texarray               metadata (version, entry count, eaid:// path of the array image)
    xxx.texarraytemp000.image  metadata (width, height, entry counts)
    xxx.texarraytemp000.sampler sampler state
    xxx.texarrayvram001.image  a GNF (2D_ARRAY): every slice, tiled, back to back  <- the pixels
Give the tool ANY of these files (or a folder); the other files of the same array are located next to it.
A matching .mipmaps file (LZ4 / raw GNF chunks, same format as normal textures) is merged in if present.

Output, in the output folder (default: texarray_out):
    <source name>_NN.dds     one file per slice, highest-res mip, de-tiled, original GPU format kept
                             e.g. overrides.teams.mp_team_select_logos.texarrayvram001_00.dds
    <source name>.json       everything parsed from the metadata files + the GNF header
Options:
    --png     also write a PNG preview of every slice
    --sheet   also write one contact-sheet PNG with all slices numbered (to find which slice is which)
    --array   also write ONE DDS texture array containing every slice (DX10 array DDS)
    --slices 0,5,10-12   only export these slices
    --info    print the parsed headers only

Usage:
    python texarray_export.py file.texarrayvram001.image [-o outdir] [--png] [--sheet]
    python texarray_export.py folder/

Requires: Python 3.8+, numpy.  Pillow is optional (PNG / sheet output only).
"""
import argparse, json, os, re, struct, sys, io
import numpy as np

# --------------------------------------------------------------------------
# Format tables
# --------------------------------------------------------------------------
# data format id -> (name, bits per element, block w, block h)   ("element" = pixel, or 4x4 block for BCn)
DFMT = {
    1: ("8", 8, 1, 1), 2: ("16", 16, 1, 1), 3: ("8_8", 16, 1, 1), 4: ("32", 32, 1, 1),
    5: ("16_16", 32, 1, 1), 6: ("10_11_11", 32, 1, 1), 7: ("11_11_10", 32, 1, 1),
    8: ("10_10_10_2", 32, 1, 1), 9: ("2_10_10_10", 32, 1, 1), 10: ("8_8_8_8", 32, 1, 1),
    11: ("32_32", 64, 1, 1), 12: ("16_16_16_16", 64, 1, 1), 13: ("32_32_32", 96, 1, 1),
    14: ("32_32_32_32", 128, 1, 1), 16: ("5_6_5", 16, 1, 1), 17: ("1_5_5_5", 16, 1, 1),
    18: ("5_5_5_1", 16, 1, 1), 19: ("4_4_4_4", 16, 1, 1), 20: ("8_24", 32, 1, 1),
    21: ("24_8", 32, 1, 1), 22: ("X24_8_32", 64, 1, 1), 32: ("GB_GR", 16, 1, 1),
    33: ("BG_RG", 16, 1, 1), 34: ("5_9_9_9", 32, 1, 1),
    35: ("BC1", 64, 4, 4), 36: ("BC2", 128, 4, 4), 37: ("BC3", 128, 4, 4),
    38: ("BC4", 64, 4, 4), 39: ("BC5", 128, 4, 4), 40: ("BC6", 128, 4, 4), 41: ("BC7", 128, 4, 4),
}
NFMT = {0: "UNORM", 1: "SNORM", 2: "USCALED", 3: "SSCALED", 4: "UINT", 5: "SINT",
        6: "SNORM_OGL", 7: "FLOAT", 9: "SRGB", 10: "UBNORM", 11: "UBNORM_OGL", 12: "UBINT", 13: "UBSCALED"}
TEXTYPE = {8: "1D", 9: "2D", 10: "3D", 11: "CUBE", 12: "1D_ARRAY", 13: "2D_ARRAY", 14: "2D_MSAA", 15: "2D_MSAA_ARRAY"}

# tile mode index -> (name, array mode, micro tile type)
#   array: LINEAR, 1D, 2D, 3D, PRT, PRT2D, PRT3D     micro: DEPTH, DISPLAY, THIN, THICK
TILEMODE = {
    0: ("Depth_2dThin_64", "2D", "DEPTH"), 1: ("Depth_2dThin_128", "2D", "DEPTH"),
    2: ("Depth_2dThin_256", "2D", "DEPTH"), 3: ("Depth_2dThin_512", "2D", "DEPTH"),
    4: ("Depth_2dThin_1K", "2D", "DEPTH"), 5: ("Depth_1dThin", "1D", "DEPTH"),
    6: ("Depth_2dThinPrt_256", "PRT2D", "DEPTH"), 7: ("Depth_2dThinPrt_1K", "PRT2D", "DEPTH"),
    8: ("Display_LinearAligned", "LINEAR", "DISPLAY"), 9: ("Display_1dThin", "1D", "DISPLAY"),
    10: ("Display_2dThin", "2D", "DISPLAY"), 11: ("Display_ThinPrt", "PRT", "DISPLAY"),
    12: ("Display_2dThinPrt", "PRT2D", "DISPLAY"),
    13: ("Thin_1dThin", "1D", "THIN"), 14: ("Thin_2dThin", "2D", "THIN"), 15: ("Thin_3dThin", "3D", "THIN"),
    16: ("Thin_ThinPrt", "PRT", "THIN"), 17: ("Thin_2dThinPrt", "PRT2D", "THIN"),
    18: ("Thin_3dThinPrt", "PRT3D", "THIN"),
    19: ("Thick_1dThick", "1D", "THICK"), 20: ("Thick_2dThick", "2D", "THICK"),
    21: ("Thick_3dThick", "3D", "THICK"), 22: ("Thick_ThickPrt", "PRT", "THICK"),
    23: ("Thick_2dThickPrt", "PRT2D", "THICK"), 24: ("Thick_3dThickPrt", "PRT3D", "THICK"),
    25: ("Thick_2dXThick", "2D", "THICK"), 26: ("Thick_3dXThick", "3D", "THICK"),
    27: ("Linear_General", "LINEAR", "THIN"),  # general linear (Neo), treated like linear-aligned
}


# --------------------------------------------------------------------------
# Header parsing
# --------------------------------------------------------------------------
class Tex:
    pass


def parse_gnf(data):
    if data[:4] != b"GNF ":
        raise ValueError("not a GNF file (magic %r)" % data[:4])
    contents_size = struct.unpack_from("<I", data, 4)[0]
    version, ntex, align_log2, streaming = struct.unpack_from("<4B", data, 8)
    file_size = struct.unpack_from("<I", data, 12)[0]
    hdr_end = 8 + contents_size           # pixel data starts here (0x100 for single textures)
    texs = []
    for i in range(ntex):
        w = struct.unpack_from("<8I", data, 0x10 + 0x20 * i)
        t = Tex()
        t.raw_words = list(w)
        t.base256 = w[0] | ((w[1] & 0xFF) << 32)
        t.min_lod = (w[1] >> 8) & 0xFFF
        t.dfmt = (w[1] >> 20) & 0x3F
        t.nfmt = (w[1] >> 26) & 0xF
        t.width = (w[2] & 0x3FFF) + 1
        t.height = ((w[2] >> 14) & 0x3FFF) + 1
        t.dst_sel = [(w[3] >> (3 * k)) & 7 for k in range(4)]
        t.base_level = (w[3] >> 12) & 0xF
        t.last_level = (w[3] >> 16) & 0xF
        t.tiling_idx = (w[3] >> 20) & 0x1F
        t.pow2pad = (w[3] >> 25) & 1
        t.type = (w[3] >> 28) & 0xF
        t.depth = (w[4] & 0x1FFF) + 1 if t.type in (10,) else 1
        t.pitch = ((w[4] >> 13) & 0x3FFF) + 1
        t.base_array = w[5] & 0x1FFF
        t.last_array = (w[5] >> 13) & 0x1FFF
        t.nslices = (t.last_array - t.base_array + 1)
        if t.type == 11:       # cube map = 6 faces
            t.nslices = 6
        texs.append(t)
    # pixel data size lives right after the T# array (0x30 for one texture)
    size_off = 0x10 + 0x20 * ntex
    pix_size = struct.unpack_from("<I", data, size_off)[0] if size_off + 4 <= len(data) else 0
    return dict(version=version, ntex=ntex, align=1 << align_log2, file_size=file_size,
                hdr_end=hdr_end, pix_size=pix_size), texs


# --------------------------------------------------------------------------
# Layout maths
# --------------------------------------------------------------------------
def align(v, a):
    return (v + a - 1) // a * a


def next_pow2(v):
    p = 1
    while p < v:
        p <<= 1
    return p


# element ordering inside an 8x8 micro tile ------------------------------------------------
def micro_order(micro, bpp):
    """returns T[y][x] -> index of that element inside the 64-element micro tile"""
    T = np.zeros((8, 8), dtype=np.int64)
    for y in range(8):
        for x in range(8):
            x0, x1, x2 = x & 1, (x >> 1) & 1, (x >> 2) & 1
            y0, y1, y2 = y & 1, (y >> 1) & 1, (y >> 2) & 1
            if micro == "DISPLAY":
                if bpp == 8:
                    b = (x0, x1, x2, y1, y0, y2)
                elif bpp == 16:
                    b = (x0, x1, x2, y0, y1, y2)
                elif bpp == 32:
                    b = (x0, x1, y0, x2, y1, y2)
                elif bpp == 64:
                    b = (x0, y0, x1, x2, y1, y2)
                else:
                    b = (y0, x0, x1, x2, y1, y2)
            else:  # THIN / DEPTH : plain morton
                b = (x0, y0, x1, y1, x2, y2)
            T[y, x] = sum(bit << i for i, bit in enumerate(b))
    return T


class Level:
    pass


def build_levels(t):
    """compute per-mip geometry + byte offset/size inside one slice's mip chain"""
    name, bpp, bw, bh = DFMT[t.dfmt]
    bpe = bpp // 8
    arr, micro = TILEMODE[t.tiling_idx][1:]
    levels, off = [], 0
    nlev = t.last_level + 1
    for l in range(nlev):
        w = max(1, t.width >> l)
        h = max(1, t.height >> l)
        if t.pow2pad and l > 0:
            w, h = next_pow2(w), next_pow2(h)
        # true (visible) size for output
        vw = max(1, t.width >> l)
        vh = max(1, t.height >> l)
        ew = (w + bw - 1) // bw          # elements (pixels, or 4x4 blocks)
        eh = (h + bh - 1) // bh
        lv = Level()
        lv.index, lv.w, lv.h, lv.ew, lv.eh = l, vw, vh, (vw + bw - 1) // bw, (vh + bh - 1) // bh
        if arr == "LINEAR":
            pitch = t.pitch if l == 0 else align(ew, max(64, 256 // bpe))
            lv.pitch, lv.hpad = pitch, eh
            lv.size = pitch * eh * bpe
        elif arr in ("1D",):
            lv.pitch, lv.hpad = align(ew, 8), align(eh, 8)
            lv.size = lv.pitch * lv.hpad * bpe
        else:
            raise NotImplementedError("tile mode %d (%s) not supported yet" % (t.tiling_idx, TILEMODE[t.tiling_idx][0]))
        lv.offset = off
        off += lv.size
        levels.append(lv)
    return levels, off


def untile_level(raw, lv, t):
    name, bpp, bw, bh = DFMT[t.dfmt]
    bpe = bpp // 8
    arr, micro = TILEMODE[t.tiling_idx][1:]
    if arr == "LINEAR":
        a = np.frombuffer(raw, np.uint8, lv.pitch * lv.hpad * bpe).reshape(lv.hpad, lv.pitch, bpe)
        return a[:lv.eh, :lv.ew].copy()
    # 1D tiled
    T = micro_order(micro, bpp)
    ty, tx = lv.hpad // 8, lv.pitch // 8
    a = np.frombuffer(raw, np.uint8, ty * tx * 64 * bpe).reshape(ty, tx, 64, bpe)
    a = a[:, :, T, :]                          # (ty, tx, y, x, bpe)
    a = a.transpose(0, 2, 1, 3, 4).reshape(ty * 8, tx * 8, bpe)
    return a[:lv.eh, :lv.ew].copy()


# --------------------------------------------------------------------------
# DDS writer
# --------------------------------------------------------------------------
DXGI = {  # (dfmt, nfmt-class) -> dxgi
    35: (71, 72), 36: (74, 75), 37: (77, 78), 38: (80, 81), 39: (83, 84), 40: (95, 96), 41: (98, 99),
}


def dxgi_for(t):
    d, n = t.dfmt, t.nfmt
    srgb = n == 9
    if d in (35, 36, 37, 41):
        return DXGI[d][1 if srgb else 0]
    if d == 38:
        return 81 if n == 1 else 80
    if d == 39:
        return 84 if n == 1 else 83
    if d == 40:
        return 96 if n == 1 else 95
    table = {1: (61, 63), 2: (56, 58), 3: (49, 51), 4: (42, 41), 5: (35, 37), 10: (28, 31),
             12: (11, 10), 11: (17, 16), 13: (6, 6), 14: (3, 2), 8: (24, 24), 16: (85, 85)}
    if d == 10 and srgb:
        return 29
    if d in table:
        a, b = table[d]
        if n == 7:
            return {2: 54, 5: 34, 12: 10, 4: 41, 11: 16, 13: 6, 14: 2}.get(d, a)
        if n == 4:
            return {1: 62, 2: 57, 3: 50, 4: 42, 5: 36, 10: 30, 12: 12}.get(d, a)
        if n == 1:
            return {1: 63, 2: 58, 3: 51, 5: 37, 10: 31, 12: 13}.get(d, a)
        return a
    return 0


def write_dds(levels_data, t, w, h, nslices=1, dxgi_override=None):
    """levels_data: list of bytes (one per mip)."""
    name, bpp, bw, bh = DFMT[t.dfmt]
    dxgi = dxgi_override if dxgi_override is not None else dxgi_for(t)
    flags = 0x1 | 0x2 | 0x4 | 0x1000 | (0x20000 if len(levels_data) > 1 else 0) | 0x80000
    caps = 0x1000 | (0x8 | 0x400000 if len(levels_data) > 1 else 0)
    pitch_or_lin = len(levels_data[0])
    hdr = b"DDS " + struct.pack("<7I", 124, flags, h, w, pitch_or_lin, 0, len(levels_data))
    hdr += b"\0" * 44
    # pixel format: DX10 extension
    hdr += struct.pack("<2I4s5I", 32, 0x4, b"DX10", 0, 0, 0, 0, 0)
    hdr += struct.pack("<5I", caps, 0, 0, 0, 0)
    misc = 0x4 if t.type == 11 else 0
    hdr += struct.pack("<5I", dxgi, 3, misc, nslices if t.type != 11 else 1, 0)
    return hdr + b"".join(levels_data)


# --------------------------------------------------------------------------
# LZ4 block decoder  (.mipmaps chunks are raw LZ4 blocks, back to back, no framing)
# --------------------------------------------------------------------------
def lz4_block(src, pos):
    """Decode one LZ4 block starting at src[pos]. The decoded data is a GNF file; its total size is
    read from the GNF header (offset 12) as soon as it has been produced, which tells us where the
    block ends. Returns (decoded_bytes, position_after_block)."""
    out = bytearray()
    out_size = None
    n = len(src)
    while True:
        tok = src[pos]; pos += 1
        lit = tok >> 4
        if lit == 15:
            while True:
                b = src[pos]; pos += 1; lit += b
                if b != 255: break
        out += src[pos:pos + lit]; pos += lit
        if out_size is None and len(out) >= 16:
            if bytes(out[:4]) != b"GNF ":
                raise ValueError("chunk does not start with GNF magic")
            out_size = struct.unpack_from("<I", out, 12)[0]
        if out_size is not None and len(out) >= out_size:
            break                                   # last sequence = literals only
        if pos >= n:
            raise ValueError("truncated LZ4 stream")
        off = src[pos] | (src[pos + 1] << 8); pos += 2
        ml = tok & 15
        if ml == 15:
            while True:
                b = src[pos]; pos += 1; ml += b
                if b != 255: break
        ml += 4
        if off == 0 or off > len(out):
            raise ValueError("bad LZ4 offset")
        st = len(out) - off
        if off >= ml:
            out += out[st:st + ml]
        else:                                       # overlapping copy = pattern repeat
            pat = bytes(out[st:])
            out += (pat * (ml // off + 1))[:ml]
        if out_size is None and len(out) >= 16:
            out_size = struct.unpack_from("<I", out, 12)[0]
    if out_size is None or len(out) != out_size:
        raise ValueError("decoded size %d != header size %s" % (len(out), out_size))
    return bytes(out), pos


# --------------------------------------------------------------------------
# texture loading: everything becomes   Tex + list of mips  [(w, h, linear_bytes, tiled_bytes)]
# --------------------------------------------------------------------------
def decode_gnf(data):
    """-> list of (Tex, info_dict, slices) ; slices = list(slice) ; slice = list of (w,h,lin,tiled)"""
    hdr, texs = parse_gnf(data)
    res = []
    for ti, t in enumerate(texs):
        fmt = DFMT.get(t.dfmt)
        if fmt is None:
            raise ValueError("unknown data format %d" % t.dfmt)
        info = dict(width=t.width, height=t.height,
                    data_format="%d (%s)" % (t.dfmt, fmt[0]), num_format="%d (%s)" % (t.nfmt, NFMT.get(t.nfmt, "?")),
                    type=TEXTYPE.get(t.type, t.type), mips_in_chunk=t.last_level + 1,
                    tile_mode="%d (%s)" % (t.tiling_idx, TILEMODE.get(t.tiling_idx, ("?",))[0]),
                    pow2pad=t.pow2pad, pitch=t.pitch, slices=t.nslices, dst_sel=t.dst_sel,
                    header_dwords=["0x%08X" % x for x in t.raw_words])
        levels, chain = build_levels(t)            # may raise NotImplementedError
        pix = data[hdr["hdr_end"]:]
        stride = align(chain, 256) if t.nslices > 1 else chain
        need = stride * (t.nslices - 1) + chain
        if len(pix) < need:
            print("  !! data has %d bytes but layout needs %d (layout guess wrong?)" % (len(pix), need))
        slices = []
        for s in range(t.nslices):
            lst = []
            for lv in levels:
                tiled = pix[s * stride + lv.offset: s * stride + lv.offset + lv.size]
                tiled = tiled + b"\0" * (lv.size - len(tiled))
                lst.append((lv.w, lv.h, untile_level(tiled, lv, t).tobytes(), tiled))
            slices.append(lst)
        res.append((t, info, slices))
    return res


def decode_mipmaps(data):
    """.mipmaps -> list of decoded GNF chunk byte strings"""
    chunks, pos = [], 0
    while pos < len(data):
        if data[pos:pos + 8] == b"GNF \xf8\0\0\0":
            # chunk stored uncompressed (a plain GNF; total length is in its header)
            size = struct.unpack_from("<I", data, pos + 12)[0]
            if pos + size > len(data):
                raise ValueError("truncated raw chunk")
            chunks.append(data[pos:pos + size]); pos += size
        else:
            blob, pos = lz4_block(data, pos)
            chunks.append(blob)
    return chunks



# --------------------------------------------------------------------------

def find_companions(path):
    """look next to a .mipmaps file for its xxx.tifvramNNN.gnf partner(s)"""
    import re
    d = os.path.dirname(os.path.abspath(path))
    name = os.path.basename(path)
    stem = re.sub(r"\.tif\.mipmaps$|\.mipmaps$", "", name, flags=re.I)
    stem_clean = re.sub(r"^[0-9a-f]{8}-(\d+_)?", "", stem)           # tolerate upload-style name prefixes
    out = []
    for f in sorted(os.listdir(d)):
        fl = f.lower()
        if not fl.endswith(".gnf"):
            continue
        if re.search(r"\.(tifvram\d+|tif)\.gnf$", fl) and (f.startswith(stem + ".") or
                                                       re.sub(r"^[0-9a-f]{8}-(\d+_)?", "", f).startswith(stem_clean + ".")):
            out.append(os.path.join(d, f))
    return out



HASH_PREFIX = re.compile(r"^[0-9a-f]{8}-")


def array_key(name):
    """'xxx.texarraytemp000.image' / 'xxxtemp000.texarray' / 'xxx.texarrayvram001.image' -> 'xxx'"""
    n = HASH_PREFIX.sub("", name)
    return re.sub(r"(\.texarray)?(temp\d+|vram\d+)?\.(texarray|image|sampler|mipmaps)$", "", n, flags=re.I)


def u32s(b):
    return list(struct.unpack("<%dI" % (len(b) // 4), b[:len(b) // 4 * 4]))


def parse_meta(files):
    meta = {}
    for f in files:
        n = f.lower()
        b = open(f, "rb").read()
        if n.endswith(".texarray") and not b.startswith(b"GNF "):
            head = u32s(b[:24])
            path = b[24:].split(b"\0")[0].decode("latin-1")
            meta["texarray"] = dict(file=os.path.basename(f), header_u32=head, image_path=path,
                                    path_length=len(path))
        elif n.endswith(".sampler"):
            meta["sampler"] = dict(file=os.path.basename(f), u32=u32s(b))
        elif n.endswith(".image") and not b.startswith(b"GNF ") and len(b) < 256:
            meta.setdefault("image_meta", []).append(dict(file=os.path.basename(f), u32=u32s(b)))
    return meta


def collect_chunks(files):
    """every GNF carrying pixels: *.image files that are GNFs, and *.mipmaps (LZ4 / raw chunks)"""
    chunks = []
    for f in files:
        b = open(f, "rb").read()
        if b.startswith(b"GNF "):
            chunks.append((os.path.basename(f), b))
        elif f.lower().endswith(".mipmaps"):
            for blob in decode_mipmaps(b):
                chunks.append((os.path.basename(f), blob))
    return chunks


def group_files(inputs):
    """-> {(dir,key): [files]}"""
    files = []
    for p in inputs:
        if os.path.isdir(p):
            for r, _, fs in os.walk(p):
                files += [os.path.join(r, f) for f in fs]
        else:
            files.append(p)
    groups = {}
    for p in files:
        if not re.search(r"\.(texarray|image|sampler|mipmaps)$", p, re.I):
            continue
        groups.setdefault((os.path.dirname(os.path.abspath(p)), array_key(os.path.basename(p))), [])
    # pull in siblings of every group from its directory
    for (d, key) in list(groups):
        for f in sorted(os.listdir(d)):
            if re.search(r"\.(texarray|image|sampler|mipmaps)$", f, re.I) and array_key(f) == key:
                groups[(d, key)].append(os.path.join(d, f))
    return groups


def parse_slices(spec, n):
    if not spec:
        return list(range(n))
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-"); out += range(int(a), int(b) + 1)
        elif part.strip():
            out.append(int(part))
    return [i for i in out if 0 <= i < n]



# ==========================================================================
# model: one common structure for plain textures (.mipmaps / .gnf) and texture arrays
# ==========================================================================
import collections
import math
import queue
import threading

EXT_RE = re.compile(r"\.(mipmaps|image)$", re.I)      # only files that carry pixel data ( .gnf leftovers, .texarray, .sampler are ignored)
UPLOAD_PREFIX = re.compile(r"^[0-9a-f]{8}-(\d+_)?")          # only ever present on re-uploaded copies
SRGB2UNORM = {72: 71, 75: 74, 78: 77, 99: 98, 29: 28}        # Pillow can't open sRGB DXGI ids; bytes are identical


def clean_name(n):
    return UPLOAD_PREFIX.sub("", n)


def is_array_file(f):
    n = os.path.basename(f).lower()
    return n.endswith((".texarray", ".sampler", ".image")) or "texarray" in n


class Entry:
    """one row in the file list = one texture (with its companions merged) or one texture array"""

    def __init__(self, kind, files, label, outbase):
        self.kind = kind                  # "tex" | "array"
        self.files = files
        self.label = label
        self.outbase = outbase
        self.loaded = None
        self.error = None
        self.sel = None                   # selected slices (None = all)
        self.thumbs = None
        self.thumb_z = None

    @property
    def key(self):
        return tuple(sorted(self.files))


class Loaded:
    pass


def scan_paths(paths):
    files, seen = [], set()
    for p in paths:
        if os.path.isdir(p):
            for r, _, fs in os.walk(p):
                for f in sorted(fs):
                    files.append(os.path.join(r, f))
        else:
            files.append(p)
    uniq = []
    for f in files:
        f = os.path.abspath(f)
        if EXT_RE.search(f) and f not in seen and os.path.isfile(f):
            if f.lower().endswith(".image"):                 # skip the 40-byte metadata .image files
                try:
                    if open(f, "rb").read(4) != b"GNF ":
                        continue
                except OSError:
                    continue
            seen.add(f); uniq.append(f)
    arr = [f for f in uniq if is_array_file(f)]
    rest = [f for f in uniq if not is_array_file(f)]
    entries = []

    # ---- texture arrays: group the 4 files of one array together
    if arr:
        for (d, key), fl in sorted(group_files(arr).items()):
            prim = next((f for f in fl if "vram" in os.path.basename(f).lower() and f.lower().endswith((".image", ".mipmaps"))),
                        next((f for f in fl if f.lower().endswith((".image", ".mipmaps"))), fl[0]))
            outbase = clean_name(re.sub(r"\.(image|mipmaps)$", "", os.path.basename(prim), flags=re.I))
            entries.append(Entry("array", fl, clean_name(os.path.basename(prim)), outbase))

    # ---- plain textures: .mipmaps (+ companion .tifvramNNN.gnf / .tif.gnf)
    consumed = set()
    mm_done = set()

    def add_mm(m):
        if m in mm_done:
            return
        mm_done.add(m)
        comps = []
        base = clean_name(re.sub(r"\.(mipmaps)$", "", os.path.basename(m), flags=re.I))
        entries.append(Entry("tex", [m] + comps, clean_name(os.path.basename(m)), base))

    for m in [f for f in rest if f.lower().endswith(".mipmaps")]:
        add_mm(m)
    entries.sort(key=lambda e: e.label.lower())
    return entries


def load_entry(e):
    """decode everything for one entry -> e.loaded"""
    meta, chunks = {}, []
    if e.kind == "array":
        meta = parse_meta(e.files)
        chunks = collect_chunks(e.files)
    else:
        for f in e.files:
            b = open(f, "rb").read()
            if f.lower().endswith(".mipmaps"):
                chunks += [(os.path.basename(f), x) for x in decode_mipmaps(b)]
            else:
                chunks.append((os.path.basename(f), b))
    if not chunks:
        raise ValueError("no pixel data found (need a GNF / .mipmaps / ...vramNNN.image file)")
    levels, top_t, top_info, sources, fmts = {}, None, None, [], set()
    for src, blob in chunks:
        for t, info, slices in decode_gnf(blob):
            fmts.add((t.dfmt, t.nfmt))
            if top_t is None or t.width * t.height > top_t.width * top_t.height:
                top_t, top_info = t, info
            sources.append(src)
            for lvl in range(len(slices[0])):
                w, h = slices[0][lvl][0], slices[0][lvl][1]
                levels.setdefault((w, h), [m[lvl][2] for m in slices])
    keys = sorted(levels, key=lambda k: (-k[0], -k[1]))
    L = Loaded()
    L.mips = [(w, h, levels[(w, h)]) for (w, h) in keys]
    L.nslices = len(L.mips[0][2])
    L.t = top_t
    top_t.width, top_t.height, top_t.last_level = L.mips[0][0], L.mips[0][1], len(L.mips) - 1
    L.info = top_info
    L.meta = meta
    L.sources = sorted(set(sources))
    L.notes = []
    if len(fmts) > 1:
        L.notes.append("mixed pixel formats found in the chain: %s" % sorted(fmts))
    last = L.mips[-1]
    ta = meta.get("texarray", {}).get("header_u32", [])
    if ta and len(ta) > 1 and ta[1] != L.nslices:
        L.notes.append("the metadata lists %d entries but the GNF stores %d slices" % (ta[1], L.nslices))
    e.loaded = L
    if e.sel is None:
        e.sel = set(range(L.nslices))
    return L


# --------------------------------------------------------------------------
# decoding for preview / PNG
# --------------------------------------------------------------------------
def decode_pil(t, w, h, lin):
    from PIL import Image
    dec = SRGB2UNORM.get(dxgi_for(t))
    dds = write_dds([lin], t, w, h, dxgi_override=dec) if dec else write_dds([lin], t, w, h)
    im = Image.open(io.BytesIO(dds))
    im.load()
    return im


def to_rgba(im, t, rebuild_z=False):
    """Pillow image -> RGBA PIL image (BC5 normal maps optionally get their blue channel rebuilt)"""
    from PIL import Image
    if im.mode != "RGBA":
        if im.mode in ("I;16", "I", "F"):
            im = im.convert("L")
        im = im.convert("RGBA")
    if rebuild_z and t.dfmt == 39:
        a = np.asarray(im).astype(np.float32)
        x = a[..., 0] / 127.5 - 1.0
        y = a[..., 1] / 127.5 - 1.0
        z = np.sqrt(np.clip(1.0 - x * x - y * y, 0.0, 1.0))
        a[..., 2] = (z * 0.5 + 0.5) * 255.0
        im = Image.fromarray(a.astype(np.uint8), "RGBA")
    return im


def placeholder(text, size=(512, 256)):
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", size, (40, 40, 44, 255))
    d = ImageDraw.Draw(im)
    d.text((12, 12), text, fill=(255, 190, 90, 255))
    return im


def ranges_text(sel, n):
    s = sorted(sel)
    if len(s) == n:
        return "all"
    if not s:
        return ""
    out, a, b = [], s[0], s[0]
    for v in s[1:]:
        if v == b + 1:
            b = v
        else:
            out.append((a, b)); a = b = v
    out.append((a, b))
    return ",".join(str(a) if a == b else "%d-%d" % (a, b) for a, b in out)


# --------------------------------------------------------------------------
# export
# --------------------------------------------------------------------------
def export_entry(e, opts, outdir, progress=None):
    """opts: mode ('top'|'separate'|'chain'), dds, png, rebuild_z, array_dds. -> list of written paths"""
    L = e.loaded or load_entry(e)
    t = L.t
    os.makedirs(outdir, exist_ok=True)
    n = L.nslices
    sl = sorted(e.sel) if e.sel is not None else list(range(n))
    pad = max(2, len(str(n - 1)))
    written = []
    mode = opts["mode"]
    total = max(1, len(sl) * (len(L.mips) if mode == "separate" else 1))
    done = 0

    def stem_of(si):
        return e.outbase if (n == 1 and e.kind == "tex") else "%s_%0*d" % (e.outbase, pad, si)

    def save_png(path, w, h, lin):
        im = to_rgba(decode_pil(t, w, h, lin), t, opts.get("rebuild_z", False))
        a = np.asarray(im)
        if a[..., 3].min() == 255:
            im = im.convert("RGB")
        im.save(path)
        written.append(path)

    for si in sl:
        stem = stem_of(si)
        if mode == "top":
            w, h, slices = L.mips[0]
            lin = slices[si]
            if opts["dds"]:
                p = os.path.join(outdir, stem + ".dds"); open(p, "wb").write(write_dds([lin], t, w, h)); written.append(p)
            if opts["png"]:
                save_png(os.path.join(outdir, stem + ".png"), w, h, lin)
            done += 1
        elif mode == "chain":
            chain = [m[2][si] for m in L.mips]
            if opts["dds"]:
                p = os.path.join(outdir, stem + ".dds")
                open(p, "wb").write(write_dds(chain, t, L.mips[0][0], L.mips[0][1])); written.append(p)
            if opts["png"]:
                save_png(os.path.join(outdir, stem + ".png"), L.mips[0][0], L.mips[0][1], chain[0])
            done += 1
        else:
            sub = os.path.join(outdir, e.outbase + "_mips")
            os.makedirs(sub, exist_ok=True)
            for idx, (w, h, slices) in enumerate(L.mips):
                nm = ("mip%d_%dx%d" % (idx, w, h)) if (n == 1 and e.kind == "tex") else ("s%0*d_mip%d_%dx%d" % (pad, si, idx, w, h))
                if opts["dds"]:
                    p = os.path.join(sub, nm + ".dds"); open(p, "wb").write(write_dds([slices[si]], t, w, h)); written.append(p)
                if opts["png"]:
                    save_png(os.path.join(sub, nm + ".png"), w, h, slices[si])
                done += 1
                if progress:
                    progress(done, total, nm)
        if progress and mode != "separate":
            progress(done, total, stem)
    if opts.get("array_dds") and n > 1 and sl and mode != "separate":
        per = [[m[2][si] for m in (L.mips if mode == "chain" else L.mips[:1])] for si in sl]
        first = write_dds(per[0], t, L.mips[0][0], L.mips[0][1], nslices=len(sl))
        dds = first[:len(first) - sum(len(x) for x in per[0])] + b"".join(b"".join(x) for x in per)
        p = os.path.join(outdir, e.outbase + "_array.dds"); open(p, "wb").write(dds); written.append(p)
    return written


# ==========================================================================
# GUI
# ==========================================================================
BG, PANEL, PANEL2, FG, DIM, ACCENT, GOOD = "#1c1c1c", "#1c1c1c", "#2b2b2b", "#ffffff", "#a0a0a0", "#60cdff", "#6ccb5f"
WARN, VIEWBG, DARK = "#fce100", "#141414", True
HOVER = "#2d2d2d"


def default_output_dir():
    """an 'output' folder next to the app (the exe when frozen, otherwise this script); created on first export"""
    base = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, "output")


def system_uses_dark():
    """Windows 10/11 'app mode' setting; dark everywhere else"""
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize")
        return winreg.QueryValueEx(k, "AppsUseLightTheme")[0] == 0
    except Exception:
        return True


def apply_palette(dark):
    """Fluent 2 neutral palettes (same values the Sun Valley / Windows 11 ttk theme uses)"""
    global BG, PANEL, PANEL2, FG, DIM, ACCENT, GOOD, WARN, VIEWBG, DARK, HOVER
    DARK = dark
    HOVER = "#2d2d2d" if dark else "#ececec"
    if dark:
        BG, PANEL, PANEL2, FG, DIM, ACCENT, GOOD, WARN, VIEWBG = "#1c1c1c", "#1c1c1c", "#2b2b2b", "#ffffff", "#a0a0a0", "#60cdff", "#6ccb5f", "#fce100", "#141414"
    else:
        BG, PANEL, PANEL2, FG, DIM, ACCENT, GOOD, WARN, VIEWBG = "#fafafa", "#fafafa", "#f3f3f3", "#1a1a1a", "#616161", "#005fb8", "#0f7b0f", "#9d5d00", "#ececec"
CONFIG_PATH = os.path.join(os.path.expanduser("~"), ".f1_texture_studio.json")
CHANNELS = ["RGBA", "RGB", "Alpha", "R", "G", "B"]
BACKGROUNDS = ["Checker", "Black", "Gray", "White"]
TILE_W = 200


def main_gui(paths):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import Image, ImageDraw, ImageTk

    try:                                   # crisp text on Windows high-DPI screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    apply_palette(system_uses_dark())
    try:
        import sv_ttk                      # noqa  (Windows 11 look)
    except ImportError:
        if not getattr(sys, "frozen", False):          # running as a script: fetch the theme once, silently
            try:
                import subprocess
                subprocess.run([sys.executable, "-m", "pip", "install", "--user", "-q", "sv-ttk"],
                               timeout=120, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=0x08000000 if os.name == "nt" else 0)
                import importlib, site
                importlib.invalidate_caches()
                site.main()
                import sv_ttk              # noqa
            except Exception:
                pass
    dnd = None
    try:
        from tkinterdnd2 import TkinterDnD, DND_FILES
        root = TkinterDnD.Tk(); dnd = DND_FILES
    except Exception:
        root = tk.Tk()
    app = App(root, tk, ttk, filedialog, messagebox, Image, ImageDraw, ImageTk, dnd)
    if paths:
        app.add_paths(paths)
    root.mainloop()


class App:
    def __init__(self, root, tk, ttk, filedialog, messagebox, Image, ImageDraw, ImageTk, dnd):
        self.root, self.tk, self.ttk = root, tk, ttk
        self.fd, self.mb = filedialog, messagebox
        self.Image, self.ImageDraw, self.ImageTk = Image, ImageDraw, ImageTk
        self.entries = []
        self.cur = None
        self.q = queue.Queue()
        self.cache = collections.OrderedDict()
        self.img = None                       # currently displayed full-res RGBA PIL image
        self.photo = None
        self.view = dict(z=1.0, cx=0.0, cy=0.0, fit=True)
        self.sheet_rects = []
        self.token = 0
        self.bg_cache = {}
        self.drag = None
        self.busy_export = False
        self.cfg = self.load_cfg()
        root.title("F1 PS4 Texture Studio")
        root.geometry("1560x860")
        root.minsize(1200, 640)
        root.configure(bg=BG)
        self.dark_titlebar()
        self.style()
        self.build()
        self.set_status("Add files or a folder (.mipmaps, texarray ...vram001.image) to begin.")
        root.after(40, self.poll)
        if dnd:
            try:
                for w in (root, self.tree, self.canvas):
                    w.drop_target_register(dnd)
                    w.dnd_bind("<<Drop>>", lambda ev: self.add_paths(list(root.tk.splitlist(ev.data))))
            except Exception:
                pass

    # ---------------------------------------------------------------- config
    def load_cfg(self):
        try:
            return json.load(open(CONFIG_PATH))
        except Exception:
            return {}

    def save_cfg(self):
        try:
            self.cfg.update(out=self.out_var.get(), mode=self.mode_var.get(), dds=self.dds_var.get(), png=self.png_var.get(),
                            bg=self.bg_var.get(), chan=self.chan_var.get())
            json.dump(self.cfg, open(CONFIG_PATH, "w"))
        except Exception:
            pass

    def relayout(self):
        """flow the toolbar groups: as many per row as fit, the zoom controls stay at the right end"""
        g, tb = self.tb_groups, self.tb
        tb.update_idletasks()
        left = ["mip", "chan", "bg"] + [k for k in ("slice", "sheet", "z") if self.tb_vis[k]]
        width = tb.winfo_width()
        width = 10 ** 6 if width <= 1 else width
        rows, x = [[]], 0
        for k in left:
            w = g[k].winfo_reqwidth() + 16
            if x + w > width and rows[-1]:
                rows.append([]); x = 0
            rows[-1].append(k); x += w
        zw = g["zoom"].winfo_reqwidth() + 16
        zoom_row = len(rows) - 1 if x + zw <= width else len(rows)
        sig = (tuple(tuple(r) for r in rows), zoom_row)
        if sig == self.tb_sig:
            return
        self.tb_sig = sig
        for w in g.values():
            w.grid_forget()
        for r, keys in enumerate(rows):
            for c, k in enumerate(keys):
                g[k].grid(row=r, column=c, sticky="w", padx=(0, 16), pady=(0 if r == 0 else 8, 0))
        g["zoom"].grid(row=zoom_row, column=0, columnspan=100, sticky="e", pady=(0 if zoom_row == 0 else 8, 0))

    def hide_tools(self):
        for k in ("slice", "sheet", "z"):
            self.show_tool(k, False)

    def show_tool(self, key, on):
        if self.tb_vis[key] != bool(on):
            self.tb_vis[key] = bool(on)
            self.relayout()

    def place_sashes(self):
        """give the side panels sensible widths on launch (once the window has its real size)"""
        pw = self.main_pw
        w = pw.winfo_width()
        if self.sash_done or w < 700:
            return
        k = max(1.0, self.root.winfo_fpixels("1i") / 96.0)
        left, right = int(340 * k), int(430 * k)
        try:
            pw.sashpos(0, left)
            pw.sashpos(1, max(left + 300, w - right))
            self.sash_done = True
        except Exception:
            pass

    def show_file_menu(self, widget):
        x, y = widget.winfo_rootx(), widget.winfo_rooty() + widget.winfo_height()
        if os.name == "nt":
            try:
                import ctypes
                from ctypes import wintypes
                u = ctypes.windll.user32
                u.CreatePopupMenu.restype = wintypes.HMENU
                u.AppendMenuW.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR]
                u.TrackPopupMenu.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                             wintypes.HWND, ctypes.c_void_p]
                u.DestroyMenu.argtypes = [wintypes.HMENU]
                try:                                          # let the real Windows menu follow the system light/dark setting
                    ux = ctypes.windll.uxtheme
                    ux[135](1); ux[136]()
                except Exception:
                    pass
                hmenu = u.CreatePopupMenu()
                for i, it in enumerate(self.menu_items):
                    if it is None:
                        u.AppendMenuW(hmenu, 0x800, 0, None)
                    else:
                        u.AppendMenuW(hmenu, 0, i + 1, it[0])
                hwnd = wintypes.HWND(u.GetParent(self.root.winfo_id()) or self.root.winfo_id())
                cmd = u.TrackPopupMenu(hmenu, 0x0100 | 0x0080 | 0x0002 * 0, x, y, 0, hwnd, None)   # RETURNCMD | NONOTIFY
                u.DestroyMenu(hmenu)
                if cmd:
                    self.root.after(10, self.menu_items[cmd - 1][1])
                return
            except Exception:
                pass
        try:
            self.fallback_menu.tk_popup(x, y)
        finally:
            self.fallback_menu.grab_release()

    def dark_titlebar(self):
        if os.name != "nt":
            return
        try:
            import ctypes
            self.root.update()
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            v = ctypes.c_int(1 if DARK else 0)
            for attr in (20, 19):                      # DWMWA_USE_IMMERSIVE_DARK_MODE (Win10 2004+/Win11)
                if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(v), 4) == 0:
                    break
        except Exception:
            pass

    # ---------------------------------------------------------------- style
    def style(self):
        ttk, root = self.ttk, self.root
        s = ttk.Style()
        try:                                   # Windows 11 / Fluent look (Sun Valley theme)
            import sv_ttk
            sv_ttk.set_theme("dark" if DARK else "light")
            s.configure("Dim.TLabel", foreground=DIM)
            s.configure("Dark.TFrame", background=BG)
            root.configure(bg=BG)
            return
        except Exception:
            pass
        s.theme_use("clam")
        s.configure(".", background=PANEL, foreground=FG, fieldbackground=PANEL2, bordercolor=PANEL2,
                    lightcolor=PANEL2, darkcolor=PANEL2, troughcolor=BG, focuscolor=PANEL)
        s.configure("TFrame", background=PANEL)
        s.configure("Dark.TFrame", background=BG)
        s.configure("TLabel", background=PANEL, foreground=FG)
        s.configure("Dim.TLabel", background=PANEL, foreground=DIM)
        s.configure("TLabelframe", background=PANEL, bordercolor=PANEL2)
        s.configure("TLabelframe.Label", background=PANEL, foreground=ACCENT)
        s.configure("TButton", background=PANEL2, foreground=FG, padding=(10, 5), borderwidth=0)
        s.map("TButton", background=[("active", "#3b3f47"), ("disabled", PANEL)], foreground=[("disabled", DIM)])
        s.configure("Accent.TButton", background=ACCENT, foreground="white", padding=(10, 7))
        s.map("Accent.TButton", background=[("active", "#6aa0ff"), ("disabled", "#34415c")])
        s.configure("TCheckbutton", background=PANEL, foreground=FG)
        s.configure("TRadiobutton", background=PANEL, foreground=FG)
        s.map("TCheckbutton", background=[("active", PANEL)])
        s.map("TRadiobutton", background=[("active", PANEL)])
        s.configure("TEntry", fieldbackground=PANEL2, foreground=FG, insertcolor=FG)
        s.configure("TCombobox", fieldbackground=PANEL2, background=PANEL2, foreground=FG, arrowcolor=FG)
        s.map("TCombobox", fieldbackground=[("readonly", PANEL2)], foreground=[("readonly", FG)])
        s.configure("TSpinbox", fieldbackground=PANEL2, background=PANEL2, foreground=FG, arrowcolor=FG)
        s.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=FG, rowheight=24, borderwidth=0)
        s.map("Treeview", background=[("selected", "#34518a")], foreground=[("selected", "white")])
        s.configure("Treeview.Heading", background=PANEL2, foreground=DIM)
        s.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=BG)
        s.configure("TPanedwindow", background=BG)
        s.configure("Sash", sashthickness=6, background=BG)
        root.option_add("*TCombobox*Listbox.background", PANEL2)
        root.option_add("*TCombobox*Listbox.foreground", FG)
        root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)

    # ---------------------------------------------------------------- layout
    def build(self):
        tk, ttk, root = self.tk, self.ttk, self.root
        root.bind("<Control-o>", lambda e: self.pick_files())
        root.bind("<Control-e>", lambda e: self.export(False))

        # stop dropdowns from leaving their text highlighted after a pick
        def unhighlight(e):
            w = e.widget
            w.after_idle(lambda: (w.selection_clear(), self.canvas.focus_set()))
        root.bind_class("TCombobox", "<<ComboboxSelected>>", unhighlight, add="+")
        root.bind_class("TCombobox", "<FocusIn>", lambda e: e.widget.after_idle(e.widget.selection_clear), add="+")

        main = ttk.PanedWindow(root, orient="horizontal")
        main.pack(fill="both", expand=True)
        self.main_pw = main
        self.sash_done = False
        main.bind("<Map>", lambda e: root.after(30, self.place_sashes))
        main.bind("<Configure>", lambda e: self.place_sashes())
        # ---- left: file list
        left = ttk.Frame(main, width=290)
        main.add(left, weight=0)
        bar = ttk.Frame(left); bar.pack(fill="x", padx=8, pady=(8, 4))
        ttk.Button(bar, text="Add files", command=self.pick_files).pack(side="left")
        ttk.Button(bar, text="Add folder", command=self.pick_folder).pack(side="left", padx=4)
        ttk.Button(bar, text="Clear all", command=self.clear).pack(side="right")
        tf = ttk.Frame(left); tf.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.tree = ttk.Treeview(tf, columns=("info",), selectmode="browse", show="tree", displaycolumns=())
        self.tree.heading("#0", text="Textures"); self.tree.heading("info", text="")
        self.tree.column("#0", width=170, minwidth=120, stretch=True); self.tree.column("info", width=34, minwidth=34, stretch=False, anchor="center")
        try:
            self.ttk.Style().layout("Treeview.Item", [("Treeview.Item.padding", {"sticky": "nswe", "children": [
                ("Treeview.Item.image", {"side": "left", "sticky": ""}), ("Treeview.Item.text", {"side": "left", "sticky": ""})]})])
        except Exception:
            pass
        self.collapsed = set()
        self.chev = self.make_chevrons()
        import tkinter.font as tkfont
        self.tree.tag_configure("folder", foreground=FG, font=tkfont.Font(family="Segoe UI Semibold" if os.name == "nt" else "TkDefaultFont", size=10, weight="normal" if os.name == "nt" else "bold"))
        self.tree.tag_configure("hover", background=HOVER)
        self.hover_row = None
        self.dismiss_img = self.make_dismiss()
        self.dismiss = tk.Label(self.tree, image=self.dismiss_img[False], bg=HOVER, bd=0, cursor="hand2")
        self.dismiss.bind("<Enter>", lambda e: self.dismiss.config(image=self.dismiss_img[True]))
        self.dismiss.bind("<Leave>", lambda e: self.dismiss.config(image=self.dismiss_img[False]))
        self.dismiss.bind("<Button-1>", lambda e: self.dismiss_clicked())
        self.tree.bind("<Motion>", self.on_tree_motion, add="+")
        self.tree.bind("<Leave>", lambda e: self.root.after(60, self.check_leave), add="+")
        self.tree.bind("<MouseWheel>", lambda e: self.hide_dismiss(), add="+")
        try:
            self.ttk.Style().configure("Treeview", rowheight=int(28 * max(1.0, self.root.winfo_fpixels("1i") / 96.0)))
        except Exception:
            pass
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=lambda a, b: (sb.set(a, b), self.hide_dismiss()))
        sb.pack(side="right", fill="y"); self.tree.pack(side="left", fill="both", expand=True)   # scrollbar first so it never gets clipped
        self.tree.bind("<<TreeviewSelect>>", self.on_select)
        self.tree.bind("<Delete>", lambda e: self.remove_selected())
        self.tree.bind("<Button-1>", self.on_tree_click, add="+")
        self.tree.bind("<Double-Button-1>", lambda e: "break" if self.tree.identify_row(e.y).startswith("d:") else None)
        self.tree.bind("<<TreeviewOpen>>", lambda e: self.folder_toggled(True))
        self.tree.bind("<<TreeviewClose>>", lambda e: self.folder_toggled(False))
        self.count_lbl = ttk.Label(left, text="", style="Dim.TLabel"); self.count_lbl.pack(anchor="w", padx=10, pady=(0, 6))

        # ---- centre: preview
        centre = ttk.Frame(main)
        main.add(centre, weight=1)
        tb = ttk.Frame(centre); tb.pack(fill="x", padx=8, pady=(8, 6))
        self.tb = tb
        tb.columnconfigure(98, weight=1)

        def group(label):
            g = ttk.Frame(tb)
            if label:
                ttk.Label(g, text=label, style="Dim.TLabel").pack(side="left", padx=(0, 6))
            return g
        g_mip = group("Mip")
        self.mip_var = tk.StringVar()
        self.mip_cb = ttk.Combobox(g_mip, textvariable=self.mip_var, state="readonly", width=13)
        self.mip_cb.pack(side="left"); self.mip_cb.bind("<<ComboboxSelected>>", lambda e: self.on_mip())
        g_chan = group("Channels")
        self.chan_var = tk.StringVar(value=self.cfg.get("chan", "RGBA"))
        c = ttk.Combobox(g_chan, textvariable=self.chan_var, values=CHANNELS, state="readonly", width=6)
        c.pack(side="left"); c.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        g_bg = group("Background")
        self.bg_var = tk.StringVar(value=self.cfg.get("bg", "Checker"))
        c = ttk.Combobox(g_bg, textvariable=self.bg_var, values=BACKGROUNDS, state="readonly", width=8)
        c.pack(side="left"); c.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        g_slice = group("Slice")                                  # only shown for texture arrays
        self.slice_var = tk.IntVar(value=0)
        self.slice_sp = ttk.Spinbox(g_slice, from_=0, to=0, width=4, textvariable=self.slice_var, command=self.on_slice)
        self.slice_sp.pack(side="left"); self.slice_sp.bind("<Return>", lambda e: self.on_slice())
        self.slice_of = ttk.Label(g_slice, text="/ 0", style="Dim.TLabel"); self.slice_of.pack(side="left", padx=(6, 0))
        g_sheet = group(None)
        self.sheet_var = tk.BooleanVar(value=False)
        self.sheet_cb = ttk.Checkbutton(g_sheet, text="Sheet", variable=self.sheet_var, command=self.refresh_preview)
        self.sheet_cb.pack(side="left")
        g_z = group(None)                                         # only shown for BC5 normal maps
        self.z_var = tk.BooleanVar(value=True)
        self.z_cb = ttk.Checkbutton(g_z, text="Rebuild normal Z", variable=self.z_var, command=self.on_z)
        self.z_cb.pack(side="left")
        g_zoom = group(None)
        ttk.Button(g_zoom, text="Fit", width=4, command=self.fit).pack(side="right")
        ttk.Button(g_zoom, text="100%", width=5, command=self.one_to_one).pack(side="right", padx=6)
        self.zoom_lbl = ttk.Label(g_zoom, text="", style="Dim.TLabel", width=5, anchor="e"); self.zoom_lbl.pack(side="right", padx=(0, 4))
        self.tb_groups = dict(mip=g_mip, chan=g_chan, bg=g_bg, slice=g_slice, sheet=g_sheet, z=g_z, zoom=g_zoom)
        self.tb_vis = dict(slice=False, sheet=False, z=False)
        self.tb_sig = None
        tb.bind("<Configure>", lambda e: self.relayout())
        self.relayout()
        self.canvas = tk.Canvas(centre, bg=VIEWBG, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        cv = self.canvas
        cv.bind("<Configure>", lambda e: self.on_resize())
        cv.bind("<MouseWheel>", self.on_wheel); cv.bind("<Button-4>", self.on_wheel); cv.bind("<Button-5>", self.on_wheel)
        cv.bind("<ButtonPress-1>", self.on_press); cv.bind("<B1-Motion>", self.on_drag)
        cv.bind("<ButtonRelease-1>", self.on_release); cv.bind("<Double-Button-1>", self.on_double)
        cv.bind("<Motion>", self.on_motion)
        cv.bind("<Enter>", lambda e: cv.focus_set())
        cv.bind("<Left>", lambda e: self.step_slice(-1)); cv.bind("<Right>", lambda e: self.step_slice(1))
        cv.bind("<f>", lambda e: self.fit()); cv.bind("<Key-1>", lambda e: self.one_to_one())

        # ---- right: info + export
        right = ttk.Frame(main, width=330)
        main.add(right, weight=0)
        info_f = ttk.LabelFrame(right, text="Details"); info_f.pack(fill="both", expand=True, padx=8, pady=(8, 6))
        self.info = tk.Text(info_f, width=40, height=14, bg=PANEL, fg=FG, bd=0, wrap="word", font=("Segoe UI", 9) if os.name == "nt" else None,
                            highlightthickness=0, padx=6, pady=4)
        self.info.pack(fill="both", expand=True, padx=2, pady=2)
        self.info.configure(state="disabled")
        self.info.tag_configure("h", foreground=ACCENT); self.info.tag_configure("warn", foreground=WARN)
        self.info.tag_configure("dim", foreground=DIM)

        ex = ttk.LabelFrame(right, text="Export"); ex.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Label(ex, text="Output folder").pack(anchor="w", padx=8, pady=(6, 0))
        of = ttk.Frame(ex); of.pack(fill="x", padx=8, pady=2)
        self.out_var = tk.StringVar(value=default_output_dir())
        # grid + sticky "nsew": whichever of the entry / button is taller, both end up the same height
        of.columnconfigure(0, weight=1)
        ttk.Entry(of, textvariable=self.out_var).grid(row=0, column=0, sticky="nsew")
        ttk.Button(of, text="...", width=3, command=self.pick_out).grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        self.mode_var = tk.StringVar(value=self.cfg.get("mode", "top"))
        for val, txt in (("top", "Highest-res mip only"), ("separate", "Every mip as its own file"),
                         ("chain", "Full mip chain in one DDS")):
            ttk.Radiobutton(ex, text=txt, value=val, variable=self.mode_var).pack(anchor="w", padx=8)
        ff = ttk.Frame(ex); ff.pack(fill="x", padx=8, pady=(4, 0))
        self.dds_var = tk.BooleanVar(value=self.cfg.get("dds", True)); self.png_var = tk.BooleanVar(value=self.cfg.get("png", False))
        ttk.Checkbutton(ff, text="DDS", variable=self.dds_var).pack(side="left")
        ttk.Checkbutton(ff, text="PNG", variable=self.png_var).pack(side="left", padx=10)
        self.arr_frame = ttk.Frame(ex)
        ttk.Label(self.arr_frame, text="Slices to export").pack(anchor="w")
        sf = ttk.Frame(self.arr_frame); sf.pack(fill="x", pady=2)
        self.sel_var = tk.StringVar(value="all")
        sf.columnconfigure(0, weight=1)
        self.sel_entry = ttk.Entry(sf, textvariable=self.sel_var); self.sel_entry.grid(row=0, column=0, sticky="nsew")
        self.sel_entry.bind("<Return>", lambda e: self.apply_sel_text()); self.sel_entry.bind("<FocusOut>", lambda e: self.apply_sel_text())
        ttk.Button(sf, text="All", width=4, command=lambda: self.set_sel("all")).grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        ttk.Button(sf, text="None", width=5, command=lambda: self.set_sel("none")).grid(row=0, column=2, sticky="nsew", padx=(4, 0))
        self.arr_dds_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.arr_frame, text="Also write one array DDS", variable=self.arr_dds_var).pack(anchor="w")
        self.arr_frame.pack(fill="x", padx=8, pady=(6, 0))
        self.arr_frame.pack_forget()
        bf = ttk.Frame(ex); bf.pack(fill="x", padx=8, pady=8)
        self.btn_one = ttk.Button(bf, text="Export selected", style="Accent.TButton", command=lambda: self.export(False))
        self.btn_one.pack(side="left", fill="x", expand=True)
        self.btn_all = ttk.Button(bf, text="Export all", command=lambda: self.export(True))
        self.btn_all.pack(side="left", padx=(6, 0))
        self.prog = ttk.Progressbar(ex, mode="determinate"); self.prog.pack(fill="x", padx=8, pady=(0, 8))

        # ---- status bar
        self.status = tk.StringVar()
        # (no status bar: the item count under the file list is the only footer)

    # ---------------------------------------------------------------- plumbing
    def ui(self, fn, *a):
        self.q.put((fn, a))

    def poll(self):
        try:
            while True:
                fn, a = self.q.get_nowait()
                fn(*a)
        except queue.Empty:
            pass
        self.root.after(40, self.poll)

    def bg(self, fn, done, token=None):
        def run():
            try:
                r, ex = fn(), None
            except Exception as e:                      # noqa
                r, ex = None, e
            self.ui(done, r, ex)
        threading.Thread(target=run, daemon=True).start()

    def set_status(self, s):
        self.status.set(s)

    # ---------------------------------------------------------------- files
    def pick_files(self):
        fs = self.fd.askopenfilenames(title="Add texture files", filetypes=[
            ("F1 PS4 texture files", "*.mipmaps *.image"), ("All files", "*.*")])
        if fs:
            self.add_paths(list(fs))

    def pick_folder(self):
        d = self.fd.askdirectory(title="Add folder")
        if d:
            self.add_paths([d])

    def pick_out(self):
        d = self.fd.askdirectory(title="Output folder", initialdir=self.out_var.get() if os.path.isdir(self.out_var.get()) else None)
        if d:
            self.out_var.set(d)

    def add_paths(self, paths):
        self.set_status("Scanning...")
        self.bg(lambda: scan_paths(paths), self._added)

    def _added(self, res, ex):
        if ex:
            self.set_status("Scan failed: %s" % ex); return
        have = {e.key for e in self.entries}
        new = [e for e in res if e.key not in have]
        self.entries += new
        self.entries.sort(key=lambda e: e.label.lower())
        self.refill()
        if new:
            self.set_status("Added %d item(s)." % len(new))
            if self.cur is None:
                for f in self.tree.get_children():
                    kids = self.tree.get_children(f)
                    if kids:
                        self.tree.selection_set(kids[0]); break
        else:
            self.set_status("Nothing new found (supported: .mipmaps and ...vram001.image).")

    @staticmethod
    def folder_of(e):
        return os.path.dirname(os.path.abspath(e.files[0]))

    @staticmethod
    def folder_title(d):
        parts = [p for p in re.split(r"[\\/]+", d) if p]
        return "\\".join(parts[-2:]) if parts else d

    def refill(self):
        sel = self.cur
        self.hover_row = None
        self.hide_dismiss()
        self.tree.delete(*self.tree.get_children())
        folders = {}
        for i, e in enumerate(self.entries):
            folders.setdefault(self.folder_of(e), []).append(i)
        for d in sorted(folders, key=str.lower):
            fid = "d:" + d
            op = d not in self.collapsed
            self.tree.insert("", "end", iid=fid, text=self.folder_text(d, op), values=("",), open=op, tags=("folder",), image=self.chev[op])
            for i in folders[d]:
                e = self.entries[i]
                self.tree.insert(fid, "end", iid=str(i), text=e.label, values=("",))
                if e is sel:
                    self.tree.selection_set(str(i))
        self.count_lbl.config(text="%d item(s)" % len(self.entries))

    def make_chevrons(self):
        """thin Explorer-style chevrons (> collapsed, v expanded), drawn at 8x and shrunk so they stay crisp at any DPI"""
        Image, ImageDraw, ImageTk = self.Image, self.ImageDraw, self.ImageTk
        k = max(1.0, self.root.winfo_fpixels("1i") / 96.0)
        px, ss = max(12, int(round(14 * k))), 8
        col = tuple(int(DIM[i:i + 2], 16) for i in (1, 3, 5)) + (255,)
        out = {}
        for is_open in (False, True):
            im = Image.new("RGBA", (px * ss, px * ss), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            u = px * ss
            w = max(2, int(round(0.11 * u)))
            if is_open:
                pts = [(0.27 * u, 0.38 * u), (0.50 * u, 0.62 * u), (0.73 * u, 0.38 * u)]
            else:
                pts = [(0.38 * u, 0.27 * u), (0.62 * u, 0.50 * u), (0.38 * u, 0.73 * u)]
            d.line(pts, fill=col, width=w, joint="curve")
            for x, y in (pts[0], pts[-1]):
                d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=col)
            out[is_open] = ImageTk.PhotoImage(im.resize((px, px), Image.LANCZOS))
        return out

    def folder_text(self, d, is_open):
        return self.folder_title(d)

    def folder_toggled(self, is_open):
        row = self.tree.focus()
        if row.startswith("d:"):
            d = row[2:]
            (self.collapsed.discard if is_open else self.collapsed.add)(d)
            self.tree.item(row, text=self.folder_text(d, is_open), image=self.chev[is_open])

    def toggle_folder(self, row):
        is_open = not bool(self.tree.item(row, "open"))
        self.tree.item(row, open=is_open)
        d = row[2:]
        (self.collapsed.discard if is_open else self.collapsed.add)(d)
        self.tree.item(row, text=self.folder_text(d, is_open), image=self.chev[is_open])

    def on_tree_click(self, ev):
        """the little x on a folder row removes that folder's items from the list (files on disk are untouched)"""
        t = self.tree
        row = t.identify_row(ev.y)
        if row.startswith("d:"):                       # click anywhere else on a folder row expands / collapses it
            self.toggle_folder(row)
            return "break"

    def make_dismiss(self):
        """thin Fluent-style close (x) icon, two tints (idle / hovered)"""
        Image, ImageDraw, ImageTk = self.Image, self.ImageDraw, self.ImageTk
        k = max(1.0, self.root.winfo_fpixels("1i") / 96.0)
        px, ss = max(22, int(round(24 * k))), 8
        out = {}
        for hov in (False, True):
            c = DIM if not hov else FG
            col = tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) + (255,)
            im = Image.new("RGBA", (px * ss, px * ss), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            u, w = px * ss, max(2, int(round(0.075 * px * ss)))
            a, b = 0.34 * u, 0.66 * u
            d.line([(a, a), (b, b)], fill=col, width=w); d.line([(a, b), (b, a)], fill=col, width=w)
            for x, y in ((a, a), (b, b), (a, b), (b, a)):
                d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=col)
            out[hov] = ImageTk.PhotoImage(im.resize((px, px), Image.LANCZOS))
        return out

    # ---- hover highlight + the remove-folder button that appears on a hovered folder row
    def set_hover(self, row):
        t = self.tree
        if row == self.hover_row:
            return
        for r, add in ((self.hover_row, False), (row, True)):
            if r and t.exists(r):
                tags = tuple(x for x in t.item(r, "tags") if x != "hover")
                t.item(r, tags=tags + (("hover",) if add else ()))
        self.hover_row = row

    def hide_dismiss(self):
        self.dismiss.place_forget()

    def on_tree_motion(self, ev):
        t = self.tree
        row = t.identify_row(ev.y)
        self.set_hover(row or None)
        if row and row.startswith("d:"):
            bb = t.bbox(row)
            if bb:
                h = self.dismiss_img[False].height()
                self.dismiss.place(x=t.winfo_width() - self.dismiss_img[False].width() - 4, y=bb[1] + max(0, (bb[3] - h) // 2))
                return
        self.hide_dismiss()

    def check_leave(self):
        w = self.root.winfo_containing(*self.root.winfo_pointerxy())
        if w is not self.tree and w is not self.dismiss:
            self.set_hover(None); self.hide_dismiss()

    def dismiss_clicked(self):
        row = self.hover_row
        self.hide_dismiss()
        if row and row.startswith("d:"):
            self.remove_folder(row[2:])

    def remove_folder(self, d):
        keep = [e for e in self.entries if self.folder_of(e) != d]
        removed = len(self.entries) - len(keep)
        self.entries = keep
        if self.cur is not None and self.cur not in keep:
            self.cur = None; self.img = None; self.cache.clear()
            self.canvas.delete("all"); self.write_info(None); self.arr_frame.pack_forget(); self.hide_tools()
            self.mip_cb.configure(values=[]); self.mip_var.set("")
        self.refill()
        self.set_status("Removed %d item(s) from the list." % removed)

    def entry_summary(self, e):
        L = e.loaded
        if e.error:
            return "error"
        if not L:
            return ""
        s = "%dx%d" % (L.mips[0][0], L.mips[0][1])
        return s + (" x%d" % L.nslices if L.nslices > 1 else "")

    def clear(self):
        self.entries = []; self.cur = None; self.img = None; self.cache.clear()
        self.refill(); self.canvas.delete("all"); self.write_info(None); self.arr_frame.pack_forget(); self.hide_tools()
        self.mip_cb.configure(values=[]); self.mip_var.set("")

    def remove_selected(self):
        if self.cur in self.entries:
            self.entries.remove(self.cur)
            self.cur = None
            self.refill()

    # ---------------------------------------------------------------- selection / loading
    def on_select(self, _=None):
        s = self.tree.selection()
        if not s or s[0].startswith("d:"):
            return
        e = self.entries[int(s[0])]
        self.cur = e
        self.token += 1
        if e.loaded:
            self.after_load(e)
            return
        self.set_status("Loading %s ..." % e.label)
        self.write_info(None, "Loading...")
        tok = self.token

        def done(res, ex):
            if ex:
                e.error = str(ex)
                if self.cur is e:
                    self.write_info(None, "Could not read this item:\n%s" % ex)
                    self.set_status("Error: %s" % ex)
                return
            if self.cur is e:
                self.after_load(e)
        self.bg(lambda: load_entry(e), done)

    def after_load(self, e):
        L = e.loaded
        self.mip_cb.configure(values=["%d:  %d x %d" % (i, m[0], m[1]) for i, m in enumerate(L.mips)])
        self.mip_cb.current(0)
        arr = L.nslices > 1
        self.slice_sp.configure(to=max(0, L.nslices - 1))
        self.show_tool("slice", arr)
        self.slice_var.set(0)
        self.slice_of.config(text="/ %d" % (L.nslices - 1))
        self.show_tool("sheet", arr)
        if not arr:
            self.sheet_var.set(False)
        elif L.nslices > 6 and not self.sheet_var.get():
            self.sheet_var.set(True)                 # big arrays open as a sheet so you see everything at once
        if arr:
            self.arr_frame.pack(fill="x", padx=8, pady=(6, 0), before=self.arr_frame.master.winfo_children()[-2])
            self.sel_var.set(ranges_text(e.sel, L.nslices))
        else:
            self.arr_frame.pack_forget()
        self.show_tool("z", L.t.dfmt == 39)
        self.write_info(e)
        self.view["fit"] = True
        self.refresh_preview()

    def write_info(self, e, text=None):
        w = self.info
        w.configure(state="normal"); w.delete("1.0", "end")
        if text:
            w.insert("end", text, "dim")
        elif e and e.loaded:
            L = e.loaded; t = L.t; I = L.info
            w.insert("end", e.outbase + "\n", "h")
            w.insert("end", "Texture array" if e.kind == "array" else "Texture", "dim")
            if L.nslices > 1:
                w.insert("end", ", %d slices" % L.nslices, "dim")
            w.insert("end", "\n\n")
            rows = [("Size", "%d x %d" % (L.mips[0][0], L.mips[0][1])), ("Format", I["data_format"]), ("Number format", I["num_format"]),
                    ("Tiling", I["tile_mode"]), ("Mips", "%d  (%s)" % (len(L.mips), ", ".join("%d" % m[0] for m in L.mips)))]
            for k, v in rows:
                w.insert("end", "%-14s" % k, "dim"); w.insert("end", "%s\n" % v)
            w.insert("end", "\nSource files\n", "h")
            for f in e.files:
                w.insert("end", "  " + os.path.basename(f) + "\n", "dim")
            if L.meta.get("texarray"):
                ta = L.meta["texarray"]
                w.insert("end", "\nArray metadata\n", "h")
                w.insert("end", "  header: %s\n  path: %s\n" % (ta["header_u32"], ta["image_path"]), "dim")
            for n in L.notes:
                w.insert("end", "\nNote: %s\n" % n, "warn")
        w.configure(state="disabled")

    # ---------------------------------------------------------------- preview
    def cur_mip(self):
        try:
            return max(0, self.mip_cb.current())
        except Exception:
            return 0

    def on_mip(self):
        old = self.img.size[0] if self.img else None
        self.refresh_preview(keep_zoom_from=old)

    def on_slice(self):
        L = self.cur.loaded if self.cur else None
        if not L:
            return
        try:
            v = int(self.slice_var.get())
        except Exception:
            v = 0
        self.slice_var.set(min(max(v, 0), L.nslices - 1))
        if self.sheet_var.get():
            self.sheet_var.set(False)
        self.refresh_preview()

    def step_slice(self, d):
        L = self.cur.loaded if self.cur else None
        if L and L.nslices > 1:
            self.slice_var.set(min(max(int(self.slice_var.get()) + d, 0), L.nslices - 1))
            self.on_slice()

    def on_z(self):
        for e in self.entries:
            e.thumbs = None
        self.cache.clear()
        self.refresh_preview()

    def refresh_preview(self, keep_zoom_from=None):
        e = self.cur
        if not e or not e.loaded:
            return
        L = e.loaded
        self.token += 1
        tok = self.token
        rz = bool(self.z_var.get())
        if self.sheet_var.get() and L.nslices > 1:
            self.show_sheet(e, rz, tok)
            return
        mip, sl = self.cur_mip(), int(self.slice_var.get())
        key = (id(e), mip, sl, rz)
        if key in self.cache:
            self.cache.move_to_end(key)
            self.set_image(self.cache[key], keep_zoom_from)
            return
        self.set_status("Decoding preview ...")
        w, h, slices = L.mips[mip]

        def work():
            try:
                return to_rgba(decode_pil(L.t, w, h, slices[sl]), L.t, rz)
            except Exception as ex:                       # noqa
                return placeholder("No preview for this pixel format:\n%s\n(export still works)" % ex)

        def done(im, ex):
            if tok != self.token or ex:
                return
            self.cache[key] = im
            while len(self.cache) > 4:
                self.cache.popitem(last=False)
            self.set_image(im, keep_zoom_from)
        self.bg(work, done)

    def set_image(self, im, keep_zoom_from=None):
        if keep_zoom_from and not self.view["fit"] and self.img is not None:
            self.view["z"] *= keep_zoom_from / im.size[0]
            self.view["cx"] *= im.size[0] / keep_zoom_from; self.view["cy"] *= im.size[0] / keep_zoom_from
        elif self.img is None or self.img.size != im.size or self.view["fit"]:
            if self.img is None or self.view["fit"] or self.img.size != im.size:
                pass
        self.img = im
        self.sheet_mode_img = False
        if self.view["fit"]:
            self.fit(redraw=False, auto=True)
        self.redraw()
        self.set_status("%d x %d" % im.size)

    # ---- sheet (all slices at once)
    def show_sheet(self, e, rz, tok):
        L = e.loaded
        mip = 0
        if e.thumbs is not None and e.thumb_z == rz:
            self.build_sheet(e); return
        self.set_status("Building contact sheet ...")
        w, h, slices = L.mips[mip]
        th = max(1, min(int(TILE_W * h / w), TILE_W * 2))

        def work():
            out = []
            for s in range(L.nslices):
                try:
                    im = to_rgba(decode_pil(L.t, w, h, slices[s]), L.t, rz)
                    im = im.resize((TILE_W, th), self.Image.BILINEAR)
                except Exception:
                    im = placeholder("n/a", (TILE_W, th))
                out.append(im)
            return out

        def done(res, ex):
            if tok != self.token or ex or res is None:
                return
            e.thumbs, e.thumb_z = res, rz
            self.build_sheet(e)
        self.bg(work, done)

    def build_sheet(self, e):
        Image, ImageDraw = self.Image, self.ImageDraw
        L = e.loaded
        th = e.thumbs
        tw, tl = th[0].size
        n = len(th)
        cols = max(1, min(8, int(math.ceil(math.sqrt(n * 1.6)))))
        rows = (n + cols - 1) // cols
        pad = 8
        sheet = Image.new("RGBA", (pad + cols * (tw + pad), pad + rows * (tl + pad)), (24, 25, 28, 255))
        d = ImageDraw.Draw(sheet)
        self.sheet_rects = []
        bgc = (80, 80, 84, 255)
        for i, im in enumerate(th):
            x, y = pad + (i % cols) * (tw + pad), pad + (i // cols) * (tl + pad)
            tile = Image.new("RGBA", im.size, bgc)
            tile.alpha_composite(im)
            sel = i in e.sel
            if not sel:
                tile = Image.blend(tile, Image.new("RGBA", tile.size, (0, 0, 0, 255)), 0.62)
            sheet.paste(tile, (x, y))
            col = (62, 200, 120, 255) if sel else (90, 60, 60, 255)
            d.rectangle([x - 3, y - 3, x + tw + 2, y + tl + 2], outline=col, width=3 if sel else 1)
            d.rectangle([x, y, x + 30, y + 15], fill=(0, 0, 0, 230))
            d.text((x + 4, y + 2), str(i), fill=(255, 235, 120, 255))
            self.sheet_rects.append((x, y, x + tw, y + tl))
        self.img = sheet
        self.sheet_mode_img = True
        if self.view["fit"]:
            self.fit(redraw=False, auto=True)
        self.redraw()
        self.set_status("Sheet: click slices to include/exclude them from the export, double-click to open one.   Selected: %d of %d"
                        % (len(e.sel), n))

    # ---- viewport
    def cv_size(self):
        return max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())

    def fit(self, redraw=True, auto=False):
        """auto=True is the automatic fit when an image is shown: small images (512x512 or less) open at 100%"""
        if self.img is None:
            return
        cw, ch = self.cv_size()
        iw, ih = self.img.size
        z = min((cw - 8) / iw, (ch - 8) / ih)
        if auto and not getattr(self, "sheet_mode_img", False) and iw <= 512 and ih <= 512:
            z = 1.0
        self.view.update(z=max(0.02, min(z, 8.0)), cx=iw / 2, cy=ih / 2, fit=True)
        if redraw:
            self.redraw()

    def one_to_one(self):
        if self.img is None:
            return
        self.view["z"] = 1.0; self.view["fit"] = False
        self.redraw()

    def on_resize(self):
        if self.img is not None:
            if self.view["fit"]:
                self.fit(redraw=False, auto=True)
            self.redraw()

    def bgimage(self, cw, ch):
        Image = self.Image
        key = (cw, ch, self.bg_var.get())
        if key not in self.bg_cache:
            if len(self.bg_cache) > 6:
                self.bg_cache.clear()
            kind = key[2]
            if kind == "Checker":
                yy, xx = np.mgrid[0:ch, 0:cw]
                c = (((xx // 10) + (yy // 10)) % 2).astype(np.uint8)
                a = np.where(c[..., None] == 0, np.uint8(70), np.uint8(100)).repeat(3, axis=2)
                im = Image.fromarray(np.dstack([a, np.full((ch, cw), 255, np.uint8)]), "RGBA")
            else:
                col = {"Black": 0, "Gray": 110, "White": 255}[kind]
                im = Image.new("RGBA", (cw, ch), (col, col, col, 255))
            self.bg_cache[key] = im
        return self.bg_cache[key]

    def redraw(self):
        Image = self.Image
        cv = self.canvas
        cv.delete("all")
        cw, ch = self.cv_size()
        if self.img is None:
            return
        z, cx, cy = self.view["z"], self.view["cx"], self.view["cy"]
        iw, ih = self.img.size
        x0, y0 = cx - cw / (2 * z), cy - ch / (2 * z)
        x1, y1 = x0 + cw / z, y0 + ch / z
        ix0, iy0 = max(0, int(math.floor(x0))), max(0, int(math.floor(y0)))
        ix1, iy1 = min(iw, int(math.ceil(x1))), min(ih, int(math.ceil(y1)))
        base = self.bgimage(cw, ch)
        if ix1 > ix0 and iy1 > iy0:
            crop = self.img.crop((ix0, iy0, ix1, iy1))
            dw, dh = max(1, int(round((ix1 - ix0) * z))), max(1, int(round((iy1 - iy0) * z)))
            rs = Image.NEAREST if z >= 1.5 else (Image.BILINEAR if z >= 1 else Image.BOX)
            crop = crop.resize((dw, dh), rs)
            mode = "RGBA" if getattr(self, "sheet_mode_img", False) else self.chan_var.get()
            if mode != "RGBA":
                if mode == "RGB":
                    crop = Image.merge("RGBA", (*crop.split()[:3], Image.new("L", crop.size, 255)))
                else:
                    idx = {"Alpha": 3, "R": 0, "G": 1, "B": 2}[mode]
                    g = crop.getchannel(idx)
                    crop = Image.merge("RGBA", (g, g, g, Image.new("L", crop.size, 255)))
            layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            layer.paste(crop, (int(round((ix0 - x0) * z)), int(round((iy0 - y0) * z))))
            base = Image.alpha_composite(base, layer)
        self.photo = self.ImageTk.PhotoImage(base.convert("RGB"))
        cv.create_image(0, 0, anchor="nw", image=self.photo)
        self.zoom_lbl.config(text="%d%%" % round(z * 100))

    # ---- mouse
    def to_img(self, mx, my):
        cw, ch = self.cv_size()
        z = self.view["z"]
        return self.view["cx"] + (mx - cw / 2) / z, self.view["cy"] + (my - ch / 2) / z

    def on_wheel(self, ev):
        if self.img is None:
            return
        up = (getattr(ev, "num", 0) == 4) or (getattr(ev, "delta", 0) > 0)
        f = 1.25 if up else 1 / 1.25
        ix, iy = self.to_img(ev.x, ev.y)
        cw, ch = self.cv_size()
        z = min(max(self.view["z"] * f, 0.02), 40.0)
        self.view.update(z=z, fit=False, cx=ix - (ev.x - cw / 2) / z, cy=iy - (ev.y - ch / 2) / z)
        self.redraw()

    def on_press(self, ev):
        self.drag = (ev.x, ev.y, self.view["cx"], self.view["cy"], False)

    def on_drag(self, ev):
        if not self.drag or self.img is None:
            return
        x, y, cx, cy, moved = self.drag
        if abs(ev.x - x) + abs(ev.y - y) > 4:
            moved = True
        if moved:
            z = self.view["z"]
            self.view.update(cx=cx - (ev.x - x) / z, cy=cy - (ev.y - y) / z, fit=False)
            self.drag = (x, y, cx, cy, True)
            self.redraw()

    def sheet_hit(self, mx, my):
        ix, iy = self.to_img(mx, my)
        for i, (a, b, c, d) in enumerate(self.sheet_rects):
            if a <= ix <= c and b <= iy <= d:
                return i
        return None

    def on_release(self, ev):
        d, self.drag = self.drag, None
        if d and not d[4] and getattr(self, "sheet_mode_img", False) and self.cur:
            i = self.sheet_hit(ev.x, ev.y)
            if i is not None:
                e = self.cur
                e.sel.symmetric_difference_update({i})
                self.sel_var.set(ranges_text(e.sel, e.loaded.nslices))
                self.build_sheet(e)

    def on_double(self, ev):
        if getattr(self, "sheet_mode_img", False):
            i = self.sheet_hit(ev.x, ev.y)
            if i is not None:
                e = self.cur
                e.sel.add(i) if False else None
                self.slice_var.set(i)
                self.sheet_var.set(False)
                self.view["fit"] = True
                self.refresh_preview()
        else:
            if self.view["fit"]:
                self.one_to_one()
            else:
                self.fit()

    def on_motion(self, ev):
        im = self.img
        if im is None or getattr(self, "sheet_mode_img", False):
            return
        ix, iy = self.to_img(ev.x, ev.y)
        x, y = int(ix), int(iy)
        if 0 <= x < im.size[0] and 0 <= y < im.size[1]:
            r, g, b, a = im.getpixel((x, y))
            self.set_status("x %d  y %d    R %d  G %d  B %d  A %d    #%02X%02X%02X" % (x, y, r, g, b, a, r, g, b))

    # ---------------------------------------------------------------- slice selection text
    def apply_sel_text(self):
        e = self.cur
        if not e or not e.loaded or e.loaded.nslices < 2:
            return
        n = e.loaded.nslices
        txt = self.sel_var.get().strip().lower()
        try:
            e.sel = set(range(n)) if txt in ("", "all") else set(parse_slices(txt, n)) if txt != "none" else set()
        except Exception:
            pass
        self.sel_var.set(ranges_text(e.sel, n))
        if self.sheet_var.get() and e.thumbs is not None:
            self.build_sheet(e)

    def set_sel(self, what):
        self.sel_var.set("all" if what == "all" else "none")
        self.apply_sel_text()

    # ---------------------------------------------------------------- export
    def export(self, everything):
        if self.busy_export:
            return
        targets = list(self.entries) if everything else ([self.cur] if self.cur else [])
        if not targets:
            self.mb.showinfo("Nothing to export", "Add and select a texture first."); return
        if not (self.dds_var.get() or self.png_var.get()):
            self.mb.showinfo("Nothing to export", "Tick DDS and/or PNG."); return
        out = self.out_var.get().strip()
        if not out:
            self.mb.showinfo("Output folder", "Choose an output folder."); return
        self.apply_sel_text()
        opts = dict(mode=self.mode_var.get(), dds=self.dds_var.get(), png=self.png_var.get(),
                    rebuild_z=bool(self.z_var.get()), array_dds=bool(self.arr_dds_var.get()))
        self.save_cfg()
        self.busy_export = True
        self.btn_one.state(["disabled"]); self.btn_all.state(["disabled"])
        self.prog.configure(value=0, maximum=max(1, len(targets)))
        self.set_status("Exporting ...")

        def work():
            written, errors = [], []
            for i, e in enumerate(targets):
                self.ui(self.set_status, "Exporting %s (%d/%d) ..." % (e.label, i + 1, len(targets)))
                try:
                    if not e.loaded:
                        load_entry(e)
                    cnt = {"n": 0}

                    def prog(done, total, name, i=i):
                        self.ui(self.prog.configure, dict(value=i + done / total))
                    written += export_entry(e, opts, out, prog)
                except Exception as ex:                     # noqa
                    errors.append("%s: %s" % (e.label, ex))
                self.ui(self.prog.configure, dict(value=i + 1))
            return written, errors

        def done(res, ex):
            self.busy_export = False
            self.btn_one.state(["!disabled"]); self.btn_all.state(["!disabled"])
            if ex:
                self.set_status("Export failed: %s" % ex); self.mb.showerror("Export failed", str(ex)); return
            written, errors = res
            self.refill() if everything else None
            msg = "Wrote %d file(s) to\n%s" % (len(written), out)
            if errors:
                msg += "\n\nProblems:\n" + "\n".join(errors)
            self.set_status("Exported %d file(s) to %s%s" % (len(written), out, "  (%d error(s))" % len(errors) if errors else ""))
            self.mb.showwarning("Export finished with problems", msg) if errors else self.mb.showinfo("Export finished", msg)
        self.bg(work, done)


def main():
    ap = argparse.ArgumentParser(description="F1 PS4 Texture Studio - preview and export textures / texture arrays")
    ap.add_argument("paths", nargs="*", help="files or folders to open")
    a = ap.parse_args()
    main_gui(a.paths)


if __name__ == "__main__":
    main()
