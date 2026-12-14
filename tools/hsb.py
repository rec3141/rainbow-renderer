"""
hsb.py — the renderer's compact hyperspectral format, plus a normal-colour preview.

File layout (.hsb, usually gzipped as .hsb.gz), little-endian:
  b"HSB1" | uint32 header length N | N bytes UTF-8 JSON header | zero pad to a multiple of 4
  uint16[h*w]        per-pixel brightness: sum over bands, 99.5th percentile -> 65535
  uint8 [h*w*bands]  per-pixel spectral shape, each pixel's peak band -> 255, band-interleaved by pixel
Header: {width, height, bands, wavelengths[], name, source, license, layout: "BIP", ...}
"""
import gzip, json, struct
import numpy as np


def pack(cube, wl, out, header_extra=None, use_gzip=True):
    """cube: [h, w, bands] float, wl: wavelengths in nm. Returns (shape uint8, bright uint16, wl sorted)."""
    cube = np.nan_to_num(np.asarray(cube, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    cube = np.clip(cube, 0, None)
    order = np.argsort(wl)
    cube, wl = cube[..., order], np.asarray(wl, float)[order]
    h, w, b = cube.shape
    total = cube.sum(-1)
    peak = cube.max(-1)
    top = float(np.percentile(total[total > 0], 99.5)) if np.any(total > 0) else 1.0
    bright = np.clip(np.rint(total / top * 65535), 0, 65535).astype("<u2")
    shape = np.zeros((h, w, b), np.uint8)
    ok = peak > 0
    shape[ok] = np.clip(np.rint(cube[ok] / peak[ok, None] * 255), 0, 255).astype(np.uint8)
    header = {"width": int(w), "height": int(h), "bands": int(b),
              "wavelengths": [round(float(x), 3) for x in wl], "layout": "BIP",
              "brightness": "uint16 sum over bands, 99.5th percentile = 65535",
              "shape": "uint8, per-pixel peak = 255"}
    header.update(header_extra or {})
    hb = json.dumps(header, separators=(",", ":")).encode()
    pre = b"HSB1" + struct.pack("<I", len(hb)) + hb
    pre += b"\0" * (-len(pre) % 4)
    opener = (lambda p: gzip.open(p, "wb", compresslevel=6)) if use_gzip else (lambda p: open(p, "wb"))
    with opener(out) as f:
        f.write(pre)
        f.write(bright.tobytes())
        f.write(shape.tobytes())
    return shape, bright, wl


# CIE 1931 2-degree colour matching functions, multi-lobe Gaussian fit (Wyman, Sloan & Shirley 2013),
# the same fit the renderer uses for its normal-colour pane
def cmf(l):
    l = np.asarray(l, float)
    def g(mu, a, b):
        t = (l - mu) * np.where(l < mu, a, b)
        return np.exp(-0.5 * t * t)
    x = 1.056 * g(599.8, .0264, .0323) + 0.362 * g(442.0, .0624, .0374) - 0.065 * g(501.1, .0490, .0382)
    y = 0.821 * g(568.8, .0213, .0247) + 0.286 * g(530.9, .0613, .0322)
    z = 1.217 * g(437.0, .0845, .0278) + 0.681 * g(459.0, .0385, .0725)
    return np.stack([x, y, z], -1)


XYZ2RGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])


def preview(shape, bright, wl, stretch_invisible=True):
    """Normal-colour RGB (uint8) as the renderer computes it: spectrum -> XYZ -> sRGB, grey-world
    white balance, 99th-percentile exposure. Spectra entirely outside 380-780 nm are shown as
    false colour (shortest third -> blue, middle -> green, longest -> red) when stretch_invisible."""
    h, w, b = shape.shape
    s = shape.reshape(-1, b).astype(np.float32)
    tot = s.sum(1)
    f = np.where(tot > 0, bright.ravel() / np.maximum(tot, 1), 0).astype(np.float32)
    vis = (wl >= 380) & (wl <= 780)
    if vis.sum() >= 3 or not stretch_invisible:
        T = (cmf(wl) @ XYZ2RGB.T).astype(np.float32)          # band -> linear RGB
    else:
        T = np.zeros((b, 3), np.float32)
        third = np.array_split(np.arange(b), 3)
        for j, idx in zip((2, 1, 0), third):
            T[idx, j] = 1.0
    lin = (s @ T) * f[:, None]
    mean = lin.mean(0)
    lin *= np.where(mean > 0, mean[1] / np.maximum(mean, 1e-12), 1)
    top = np.percentile(lin.max(1), 99) or 1.0
    v = np.clip(lin / top, 0, 1)
    v = np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055)
    return (v.reshape(h, w, 3) * 255 + 0.5).astype(np.uint8)
