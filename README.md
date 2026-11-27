# Photo Palettizer

Turn any photo into a small, hand-picked-feeling color palette, and repaint the
photo using only those colors. Every color in the palette is a **real pixel
from the source image**, chosen to balance two things:

- **distinctness**: how far it sits from the colors already picked, measured
  in the perceptual CIE LAB color space, and
- **commonness**: how much of the image it actually covers.

The result keeps the small, vivid accents (red brick, an orange kayak, autumn
leaves) that standard clustering tends to average away into mud.

| Original | K-means (k = 14) | Distinctness-weighted (k = 10) |
|---|---|---|
| ![original](examples/mizzou/mizzou.jpg) | ![kmeans](examples/mizzou/kmeans_14.jpg) | ![distinctness](examples/mizzou/distinctness_weighting_10_quant8.jpg) |

## Quick start

```bash
pip install -r requirements.txt
python palettize.py examples/mizzou/mizzou.jpg
```

Outputs land in `palette_output/`:

| File | What it is |
|---|---|
| `<name>_segmented_image.png` | The photo repainted with only the palette colors |
| `<name>_palette_strip.png` | The palette as one strip, in rainbow order |
| `<name>_palette_with_segmented.png` | Original, repainted, and labeled palette side by side |
| `segmented_masks/` | One image per palette color showing where it's used (handy for printmaking or layer-by-layer painting) |
| `swatches/` | One 200×200 swatch per color, named with its RGB value and pixel count |

Works with `.jpg`, `.png`, `.heic` (iPhone photos), and transparent PNGs.

## How it works

The main script is [`palettize.py`](palettize.py). Settings live at the top of the
file.

1. **Quantize to find candidates.** Photos have millions of nearly identical
   colors, so pixels are first binned by rounding each channel down to a
   multiple of `quant_step` (`quant_step = 8` merges colors within 8 levels of
   each other). Bins smaller than `min_pixels` are dropped as specks.

2. **Snap each bin to a real pixel.** Instead of averaging a bin (which
   invents colors that never appear in the photo), each bin is represented by
   the **most frequent exact color inside it**. To do that fast, every pixel's
   `(quantized bin, exact RGB)` pair is packed into one `uint64` key, so a
   single `np.unique` call counts every pair at once.

3. **Score how common each color is**, on a log scale so the sky doesn't
   drown out everything else:

   $$f_i = \frac{\log(1 + n_i)}{\max_j \log(1 + n_j)}$$

4. **Greedily pick the palette in LAB space.** Start with the most common
   color(s) (`n_common_keep`), then repeatedly add the candidate with the best
   hybrid score:

   $$s_i = w_d \cdot \frac{d_i}{\max_j d_j} + w_c \cdot f_i, \qquad d_i = \min_{p \in \text{palette}} \lVert \text{LAB}_i - \text{LAB}_p \rVert$$

   with `distinctness_weight` $w_d = 0.7$ and `commonness_weight`
   $w_c = 0.3$ by default. Candidates closer than `min_lab_separation` (ΔE 8) to
   an existing pick get their score cut to 35%, so near-duplicates are rarely
   chosen.

5. **Repaint the image.** Each pixel takes the nearest palette color in LAB.
   Rather than measuring every pixel, the script measures each *unique* color
   once (in chunks, to keep memory in check) and maps the labels back. That
   makes full-resolution phone photos practical.

6. **Sort for display.** The palette is shown in rainbow (hue) order, with
   low-saturation grays at the end sorted light to dark.

### Settings worth playing with

| Setting | Default | Effect |
|---|---|---|
| `n_colors` | 14 | Palette size |
| `quant_step` | 8 | Lower (0–2) for pixel art or flat graphics, higher (4+) for photos |
| `distinctness_weight` / `commonness_weight` | 0.70 / 0.30 | Push toward a spread-out palette vs. the image's dominant colors |
| `min_lab_separation` | 8.0 | Minimum ΔE before a candidate stops being penalized as a near-duplicate |
| `n_common_keep` | 1 | How many of the most common colors are always kept |
| `transparency_mode` | `ignore` | `ignore` transparent pixels, or composite onto `white` / `black` |

## Baselines and experiments

| Script | What it does |
|---|---|
| [`baselines/kmeans_palette.py`](baselines/kmeans_palette.py) | K-means in LAB (optionally snapped to the nearest real pixel) for comparison |
| [`baselines/meanshift_palette.py`](baselines/meanshift_palette.py) | Mean shift in LAB with an estimated bandwidth, so the palette size isn't fixed |
| [`experimental/adaptive_palette.py`](experimental/adaptive_palette.py) | Measures the image (color spread, hue dominance, detail) and auto-tunes palette size, `quant_step`, `min_pixels` and the weights, then prunes near-duplicate colors after segmentation |

All take the image path the same way: `python baselines/kmeans_palette.py photo.jpg`.

Comparing the three on the Mizzou photo shows the trade-off: k-means and mean
shift spend most of their colors on the large sky and tree regions and blend
the brick and dome highlights into neighboring tones, while the distinctness
weighting keeps them as their own colors.

| K-means (k = 10) | Mean shift | Distinctness-weighted (k = 10, quant 6) |
|---|---|---|
| ![](examples/mizzou/kmeans_10.jpg) | ![](examples/mizzou/meanshift_8.jpg) | ![](examples/mizzou/distinctness_weighting_10_quant6.jpg) |

## How it got here

The [`history/`](history/) folder keeps each earlier version as written, so you
can follow how the idea developed. These scripts still point at the photo they
were first tested on, so swap in your own image path to run them.

| Version | Idea | What I learned |
|---|---|---|
| [v1](history/v1_channel_split.py) | Split a photo into R, G, B channel images and recombine them with a screen blend | The starting point: how color layers stack, like layers in Procreate |
| [v2](history/v2_channel_tints.py) | Pure, white-tinted, and soft-tinted channel versions | Channels alone don't give a usable palette |
| [v3](history/v3_kmeans.py) | K-means on raw RGB pixels | Works, but cluster centers are averages, so the palette is muddy and the colors never actually appear in the photo |
| [v4](history/v4_median_cut.py) | Pillow's median-cut quantizer | No averaging, but small vivid regions disappear |
| [v5](history/v5_median_cut_candidates.py) | Median cut to ~256 candidates, then drop specks and always keep the most common colors | Separating "find candidates" from "choose the palette" was the key step |
| [v6](history/v6_lab_distinctness.py) | Choose from the candidates by distance in CIE LAB | Perceptual distance picks colors that actually *look* different |
| [v7](history/v7_real_pixel_hybrid.py) | Candidates are unique real pixels; hybrid distinctness + log-frequency score with a minimum ΔE | The core of the current method |
| v8 ([`palettize.py`](palettize.py)) | Quantized bins snapped to their most common real pixel, faster unique-color segmentation, masks, swatches, transparency, HEIC | Current version |
| v9 ([`experimental/`](experimental/adaptive_palette.py)) | Auto-tune every parameter from image statistics | Promising, but less predictable than picking settings by hand |

## Live demo

A browser version of the selection step runs on my website (Portfolio → card
V): upload a photo and adjust the palette size and weights live.

## Requirements

Python 3.10+ and the packages in [`requirements.txt`](requirements.txt).
`pillow-heif` is only needed for iPhone `.heic` photos.
