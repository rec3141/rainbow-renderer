#!/usr/bin/env python3
"""
hsb_convert.py — pack a hyperspectral cube into the renderer's compact .hsb format.

File layout (little-endian):
  bytes 0-3   b"HSB1"
  bytes 4-7   uint32  header length N
  N bytes     UTF-8 JSON header: {width, height, bands, wavelengths[], name, source, layout:"BIP", ...}
  pad         zero bytes up to the next multiple of 4
  uint16[h*w]         per-pixel brightness (sum over bands, 99.5th percentile -> 65535)
  uint8 [h*w*bands]   per-pixel spectral SHAPE, each pixel's peak band -> 255, band-interleaved by pixel

Storing shape and brightness separately keeps the spectral shape of dark pixels intact at 8 bits
and lets the renderer choose how much brightness to apply. Output is gzipped unless --no-gzip.

Inputs supported:
  --foster  FILE.mat           Foster/Nascimento/Amano scenes (variable 'hsi', 400..720 nm step 10)
  --cave    DIR                CAVE scene folder of 31 16-bit PNGs (400..700 nm step 10)
  --npy     FILE.npy --wl ...  any [height, width, bands] array, with wavelengths as "400:720:10" or a comma list
"""
import argparse, gzip, json, os, struct, glob
import numpy as np


def load_foster(path):
    import scipy.io as sio
    cube = sio.loadmat(path, variable_names=["hsi"])["hsi"]
    return cube.astype(np.float32), np.arange(400, 400 + 10 * cube.shape[2], 10, dtype=float)


def load_cave(folder):
    from PIL import Image
    files = sorted(glob.glob(os.path.join(folder, "**", "*_ms_*.png"), recursive=True))
    if len(files) != 31:
        raise SystemExit(f"expected 31 band PNGs in {folder}, found {len(files)}")
    bands = []
    for f in files:
        a = np.asarray(Image.open(f)).astype(np.float32)
        bands.append(a[..., 0] if a.ndim == 3 else a)
    return np.stack(bands, -1), np.arange(400, 701, 10, dtype=float)


def parse_wl(s, n):
    if ":" in s:
        a, b, step = (float(x) for x in s.split(":"))
        wl = np.arange(a, b + step / 2, step)
    else:
        wl = np.array([float(x) for x in s.split(",")])
    if len(wl) != n:
        raise SystemExit(f"{len(wl)} wavelengths given for {n} bands")
    return wl


def pack(cube, wl, name, source, out, use_gzip=True, extra=None):
    cube = np.nan_to_num(cube, nan=0.0, posinf=0.0, neginf=0.0)
    cube = np.clip(cube, 0, None)
    h, w, b = cube.shape
    order = np.argsort(wl)                      # renderer expects ascending wavelengths
    cube, wl = cube[..., order], np.asarray(wl, float)[order]

    total = cube.sum(-1)
    peak = cube.max(-1)
    top = float(np.percentile(total[total > 0], 99.5)) if np.any(total > 0) else 1.0
    bright = np.clip(np.rint(total / top * 65535), 0, 65535).astype("<u2")

    shape = np.zeros((h, w, b), np.uint8)
    ok = peak > 0
    shape[ok] = np.clip(np.rint(cube[ok] / peak[ok, None] * 255), 0, 255).astype(np.uint8)

    header = {"width": int(w), "height": int(h), "bands": int(b),
              "wavelengths": [round(float(x), 3) for x in wl],
              "name": name, "source": source, "layout": "BIP",
              "brightness": "uint16 sum over bands, 99.5th percentile = 65535",
              "shape": "uint8, per-pixel peak = 255"}
    if extra:
        header.update(extra)
    hb = json.dumps(header, separators=(",", ":")).encode()
    pre = b"HSB1" + struct.pack("<I", len(hb)) + hb
    pre += b"\0" * (-len(pre) % 4)
    payload = pre + bright.tobytes() + shape.tobytes()

    opener = (lambda p: gzip.open(p, "wb", compresslevel=6)) if use_gzip else (lambda p: open(p, "wb"))
    with opener(out) as f:
        f.write(payload)
    return {"file": os.path.basename(out), "size": [h, w, b], "wl": [float(wl[0]), float(wl[-1])],
            "MB_raw": round(len(payload) / 1e6, 1), "MB_file": round(os.path.getsize(out) / 1e6, 1),
            "dark_pixels": round(float((~ok).mean()), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--foster"); src.add_argument("--cave"); src.add_argument("--npy")
    ap.add_argument("--wl", help="wavelengths for --npy: 'start:stop:step' or comma list (nm)")
    ap.add_argument("--name", default=None); ap.add_argument("--source", default="")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--no-gzip", action="store_true")
    a = ap.parse_args()
    if a.foster:
        cube, wl = load_foster(a.foster); name = a.name or os.path.splitext(os.path.basename(a.foster))[0]
    elif a.cave:
        cube, wl = load_cave(a.cave); name = a.name or os.path.basename(os.path.normpath(a.cave))
    else:
        cube = np.load(a.npy).astype(np.float32)
        if not a.wl:
            raise SystemExit("--npy needs --wl")
        wl = parse_wl(a.wl, cube.shape[2]); name = a.name or os.path.splitext(os.path.basename(a.npy))[0]
    print(json.dumps(pack(cube, wl, name, a.source, a.out, not a.no_gzip)))


if __name__ == "__main__":
    main()
