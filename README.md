# Rainbow renderer

A browser renderer for hyperspectral images. Every pixel draws one wavelength at a time from its own measured spectrum and shows that colour until it is drawn again, so a scene flickers through the light it is made of. Averaged over enough draws (in the *Physical* colour mode) it converges to the scene's ordinary colour.

Live: **https://northinglab.com/rainbow/**

## What's here

| Path | What it is |
|---|---|
| `site/view.html` | The renderer: one self-contained page. WebGPU compute engine with a CPU fallback. |
| `site/index.html` | The gallery, built from `library/manifest.json` on the server, plus two fractal demos. |
| `tools/hsb.py` | The `.hsb` format (writer) and a normal-colour preview. |
| `tools/build_library.py` | Downloads the source collections, converts them, writes thumbnails and the manifest. |
| `tools/hsb_convert.py` | Converts your own cube (Foster `.mat`, CAVE PNG folder, or any NumPy array) to `.hsb.gz`. |
| `deploy.sh` | Copies the pages to the web server. |

## The renderer

The page keeps the controls to a minimum: every pixel is redrawn each frame at the display's own refresh rate, wavelengths are drawn continuously, and colour uses the *Physical* mode. Visible controls are the refresh rate (up to the display's rate), the number of recent draws each pixel averages (default 6), the wavelength range, and the layout.

- **Sampling.** Each redrawn pixel draws a wavelength with probability proportional to its spectrum, either at band centres or continuously (linear interpolation between bands).
- **Colour.** *Physical*: draws are weighted by x̄+ȳ+z̄ and shown as the white-balanced linear colour of that wavelength divided by its weight, so the average converges to the true colour. *Even rainbow*: hue spread evenly across the chosen range. *Spectral colour*: the colour of monochromatic light.
- **Averaging.** Each pixel can show the average of its last 1–32 draws.
- **Timing.** 1 Hz up to the display's refresh rate (120 Hz on ProMotion); five redraw patterns.
- **Normal colour.** A conventional rendering (CIE 1931, grey-world white balance) beside the animation.
- **Fractal demos.** A Buddhabrot (each escaping orbit of z → z² + c adds its path, banded by escape time) and a Mandelbrot set (each pixel's spectrum from the smoothed escape times of 2 × 2 samples), both computed in a worker. Open with `view.html?demo=buddhabrot` or `?demo=mandelbrot`.

## The `.hsb` format

Little-endian: `HSB1`, uint32 header length, a JSON header (`width`, `height`, `bands`, `wavelengths`, `name`, `source`, `license`, `layout: "BIP"`), zero padding to 4 bytes, then uint16 per-pixel brightness (sum over bands, 99.5th percentile = 65535) and uint8 per-pixel spectral shape (peak band = 255), band-interleaved by pixel. Usually gzipped.

## Building the library

```sh
pip install numpy scipy pillow
python tools/build_library.py --out library --jobs 2          # all collections
python tools/build_library.py --only cave --limit 3           # quick test
```

## Data and credits

| Collection | Licence | Credit |
|---|---|---|
| Natural scenes, Portugal (30 scenes) | CC BY 4.0 | Nascimento, Amano & Foster (2016) *Vision Research* 120:39–44. [figshare](https://figshare.manchester.ac.uk/articles/dataset/Hyperspectral_Images_for_Local_Illumination_in_Natural_Scenes_2015/32147119) |
| CAVE multispectral objects (20 scenes) | Research use, see source | Yasuma, Mitsunaga, Iso & Nayar (2010) *IEEE Trans. Image Processing* 19(9). [CAVE](https://www.cs.columbia.edu/CAVE/databases/multispectral/) |

The code is MIT licensed. The image data keeps its own licences.
