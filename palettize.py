import os
import sys
from pathlib import Path
import colorsys

import numpy as np
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
from pillow_heif import register_heif_opener
from skimage.color import rgb2lab

register_heif_opener()

# =========================
# User settings
# =========================
# Pass an image on the command line, e.g. `python palettize.py examples/mizzou/mizzou.jpg`
image_path = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"   # works with .png, .jpg, .jpeg, .heic, etc.
n_colors = 14

# Sampling
sample_stride = 1

# Quantization helps photos a lot by merging near-identical colors before counting.
# set lower for pixel art or images with few colors (0-2), higher for photos with many colors (4+)
quant_step = 8

# Ignore tiny color bins after quantization
min_pixels = 40

# Limit number of candidate bins
max_candidates = 5000

# Keep some of the most common colors no matter what
n_common_keep = 1

# Hybrid scoring
distinctness_weight = 0.70
commonness_weight = 0.30
min_lab_separation = 8.0

# Transparency handling
# Options:
#   "ignore"   -> transparent pixels do not affect palette and remain white in output
#   "white"    -> composite on white
#   "black"    -> composite on black
transparency_mode = "ignore"

# Output folder
output_dir = "palette_output"


# =========================
# Helpers
# =========================
def rgb_to_lab(rgb_array: np.ndarray) -> np.ndarray:
    rgb_float = rgb_array.astype(np.float32) / 255.0
    return rgb2lab(rgb_float.reshape(-1, 1, 3)).reshape(-1, 3).astype(np.float32)


def sanitize_filename(name: str) -> str:
    keep = []
    for ch in name:
        if ch.isalnum() or ch in ("-", "_", "."):
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep)


def load_image_any_format(path: str, transparency_mode: str = "ignore"):
    """
    Returns:
        img_rgb_pil: PIL RGB image for display/segmentation base
        img_rgb: HxWx3 uint8 numpy array
        valid_mask: HxW boolean, True where pixels should count toward palette extraction
    """
    img = Image.open(path)

    # Respect EXIF orientation for JPG/HEIC/etc.
    img = ImageOps.exif_transpose(img)

    # Detect alpha/transparency
    has_alpha = (
        img.mode in ("RGBA", "LA")
        or (img.mode == "P" and "transparency" in img.info)
    )

    if has_alpha:
        rgba = img.convert("RGBA")
        rgba_array = np.array(rgba)
        rgb = rgba_array[:, :, :3]
        alpha = rgba_array[:, :, 3]

        if transparency_mode == "ignore":
            # Keep RGB values as-is, but ignore transparent pixels in palette extraction.
            # For visualization/segmentation base, show transparent pixels on white.
            vis_rgb = rgb.copy()
            vis_rgb[alpha == 0] = 255
            valid_mask = alpha > 0
            img_rgb = vis_rgb

        elif transparency_mode == "white":
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            composited = Image.alpha_composite(bg, rgba).convert("RGB")
            img_rgb = np.array(composited)
            valid_mask = np.ones(img_rgb.shape[:2], dtype=bool)

        elif transparency_mode == "black":
            bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            composited = Image.alpha_composite(bg, rgba).convert("RGB")
            img_rgb = np.array(composited)
            valid_mask = np.ones(img_rgb.shape[:2], dtype=bool)

        else:
            raise ValueError("transparency_mode must be one of: ignore, white, black")

    else:
        # Normalize weird modes safely
        # Handles L, P, CMYK, I, F, etc.
        img_rgb_pil = img.convert("RGB")
        img_rgb = np.array(img_rgb_pil)
        valid_mask = np.ones(img_rgb.shape[:2], dtype=bool)

    img_rgb_pil = Image.fromarray(img_rgb)
    return img_rgb_pil, img_rgb, valid_mask


def quantize_pixels(pixels: np.ndarray, step: int) -> np.ndarray:
    """
    Quantize RGB pixels into bins.
    Example: step=12 merges nearby colors together for counting.
    """
    if step <= 1:
        return pixels.copy()
    q = (pixels.astype(np.uint16) // step) * step
    return np.clip(q, 0, 255).astype(np.uint8)


def pack_rgb(rgb: np.ndarray) -> np.ndarray:
    rgb_u32 = rgb.astype(np.uint32)
    return (rgb_u32[:, 0] << 16) | (rgb_u32[:, 1] << 8) | rgb_u32[:, 2]


def unpack_rgb(packed: np.ndarray) -> np.ndarray:
    p = packed.astype(np.uint32)
    return np.stack(
        [
            (p >> 16) & 255,
            (p >> 8) & 255,
            p & 255,
        ],
        axis=1,
    ).astype(np.uint8)


def choose_real_pixel_representatives(
    quantized_pixels: np.ndarray,
    sampled_pixels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    For each quantized bin, choose one exact real sampled pixel color as representative.
    Representative = most frequent real color inside that quantized bin.

    Returns:
        q_packed: unique quantized bins (packed RGB, uint32)
        rep_packed: representative real colors for each q_packed (packed RGB, uint32)
        q_counts: pixel counts per quantized bin
    """
    q_packed = pack_rgb(quantized_pixels)
    real_packed = pack_rgb(sampled_pixels)

    q_unique, q_counts = np.unique(q_packed, return_counts=True)

    # Pair key packs (quantized_bin, real_color) for fast grouped counting.
    pair_keys = (q_packed.astype(np.uint64) << 24) | real_packed.astype(np.uint64)
    pair_unique, pair_counts = np.unique(pair_keys, return_counts=True)

    pair_q = (pair_unique >> 24).astype(np.uint32)
    pair_real = (pair_unique & ((1 << 24) - 1)).astype(np.uint32)

    # For each quantized bin, take the real color with max count.
    order = np.lexsort((-pair_counts, pair_q))
    pair_q_sorted = pair_q[order]
    pair_real_sorted = pair_real[order]
    first_idx = np.unique(pair_q_sorted, return_index=True)[1]

    rep_q = pair_q_sorted[first_idx]
    rep_real = pair_real_sorted[first_idx]

    idx = np.searchsorted(rep_q, q_unique)
    rep_for_q = rep_real[idx]

    return q_unique, rep_for_q, q_counts


def rainbow_sort_indices(colors: np.ndarray, sat_threshold: float = 0.08) -> np.ndarray:
    """
    Sort colors into rainbow order by hue.
    Low-saturation colors (grays) are placed at the end, sorted by brightness.
    """
    hsv = np.array(
        [colorsys.rgb_to_hsv(c[0] / 255.0, c[1] / 255.0, c[2] / 255.0) for c in colors],
        dtype=np.float32,
    )
    hue = hsv[:, 0]
    sat = hsv[:, 1]
    val = hsv[:, 2]

    chroma_idx = np.where(sat >= sat_threshold)[0]
    neutral_idx = np.where(sat < sat_threshold)[0]

    chroma_sorted = chroma_idx[np.argsort(hue[chroma_idx])]
    neutral_sorted = neutral_idx[np.argsort(val[neutral_idx])[::-1]]

    return np.concatenate([chroma_sorted, neutral_sorted]).astype(np.int32)


# =========================
# Load image
# =========================
os.makedirs(output_dir, exist_ok=True)
base_name = sanitize_filename(Path(image_path).stem)

img, img_array, valid_mask = load_image_any_format(
    image_path,
    transparency_mode=transparency_mode
)

# Sample with stride
sampled_rgb = img_array[::sample_stride, ::sample_stride]
sampled_valid = valid_mask[::sample_stride, ::sample_stride]

sampled_pixels = sampled_rgb[sampled_valid]

if sampled_pixels.size == 0:
    raise ValueError("No visible pixels found. Check transparency handling.")

# =========================
# Build candidate colors
# =========================
# Quantize first so photographs do not fragment into millions of exact colors
quantized_sampled_pixels = quantize_pixels(sampled_pixels, quant_step)

# Count quantized bins and pick a real-pixel representative for each bin
q_packed, rep_packed, counts = choose_real_pixel_representatives(
    quantized_sampled_pixels,
    sampled_pixels,
)

# Sort by count descending
order = np.argsort(counts)[::-1]
q_packed = q_packed[order]
rep_packed = rep_packed[order]
counts = counts[order]

# Filter tiny bins
keep = counts >= min_pixels
q_packed = q_packed[keep]
rep_packed = rep_packed[keep]
counts = counts[keep]

if len(q_packed) == 0:
    raise ValueError(
        "No candidate colors left after filtering. Lower min_pixels or quant_step."
    )

if len(q_packed) > max_candidates:
    q_packed = q_packed[:max_candidates]
    rep_packed = rep_packed[:max_candidates]
    counts = counts[:max_candidates]

# De-duplicate in case multiple bins map to the same exact real color.
# Aggregate counts (instead of taking first index) so commonness stays correct.
colors_packed, inv = np.unique(rep_packed, return_inverse=True)
agg_counts = np.zeros(len(colors_packed), dtype=np.int64)
np.add.at(agg_counts, inv, counts)
counts = agg_counts
colors = unpack_rgb(colors_packed)

# Resort by count descending after dedupe
order = np.argsort(counts)[::-1]
colors = colors[order]
counts = counts[order]

n_colors_eff = min(n_colors, len(colors))
n_common_keep_eff = min(n_common_keep, n_colors_eff)

colors_lab = rgb_to_lab(colors)

# Frequency score
freq_score = np.log1p(counts.astype(np.float32))
freq_score /= (freq_score.max() + 1e-9)

# =========================
# Hybrid palette selection
# =========================
selected_indices = list(range(n_common_keep_eff))
remaining_indices = list(range(n_common_keep_eff, len(colors)))

while len(selected_indices) < n_colors_eff and remaining_indices:
    rem_idx = np.array(remaining_indices, dtype=np.int32)

    selected_lab = colors_lab[selected_indices]
    remaining_lab = colors_lab[rem_idx]

    dists = np.linalg.norm(
        remaining_lab[:, None, :] - selected_lab[None, :, :],
        axis=2,
    )
    min_dists = dists.min(axis=1)
    dist_score = min_dists / (min_dists.max() + 1e-9)

    score = (
        distinctness_weight * dist_score
        + commonness_weight * freq_score[rem_idx]
    )

    if min_lab_separation > 0:
        score = np.where(min_dists >= min_lab_separation, score, score * 0.35)

    next_pos = int(np.argmax(score))
    next_idx = int(rem_idx[next_pos])

    selected_indices.append(next_idx)
    remaining_indices.remove(next_idx)

palette = colors[selected_indices].astype(np.uint8)
palette_counts = counts[selected_indices]

# Reorder selected palette into rainbow order for output.
rainbow_order = rainbow_sort_indices(palette)
palette = palette[rainbow_order]
palette_counts = palette_counts[rainbow_order]

print("Selected palette (final colors are exact source pixels):")
for i, (color, c) in enumerate(zip(palette, palette_counts), start=1):
    print(f"{i}: RGB({color[0]}, {color[1]}, {color[2]})  n={int(c)}")

# =========================
# Segment full image
# =========================
palette_lab = rgb_to_lab(palette)

# Faster segmentation: map each unique RGB in the image once, then expand back.
pixels = img_array.reshape(-1, 3)
pixel_packed = pack_rgb(pixels)
unique_packed, inverse = np.unique(pixel_packed, return_inverse=True)
unique_rgb = unpack_rgb(unique_packed)

unique_labels = np.empty(unique_rgb.shape[0], dtype=np.uint16)
chunk_size = 200000
for start in range(0, unique_rgb.shape[0], chunk_size):
    end = min(start + chunk_size, unique_rgb.shape[0])
    pix_lab = rgb_to_lab(unique_rgb[start:end])
    d2 = ((pix_lab[:, None, :] - palette_lab[None, :, :]) ** 2).sum(axis=2)
    unique_labels[start:end] = np.argmin(d2, axis=1).astype(np.uint16)

labels = unique_labels[inverse]

labels_2d = labels.reshape(img_array.shape[:2])
segmented_array = palette[labels].reshape(img_array.shape)

# If transparency_mode == ignore, show originally transparent pixels as white
if transparency_mode == "ignore":
    segmented_array[~valid_mask] = 255

Image.fromarray(segmented_array).save(
    os.path.join(output_dir, f"{base_name}_segmented_image.png")
)

# =========================
# Save masks
# =========================
mask_dir = os.path.join(output_dir, "segmented_masks")
os.makedirs(mask_dir, exist_ok=True)

for i, color in enumerate(palette):
    mask = labels_2d == i

    if transparency_mode == "ignore":
        mask = mask & valid_mask

    mask_img = np.full_like(img_array, 255, dtype=np.uint8)
    mask_img[mask] = color

    Image.fromarray(mask_img).save(
        os.path.join(
            mask_dir,
            f"{base_name}_mask_{i+1}_{color[0]}_{color[1]}_{color[2]}.png"
        )
    )

# =========================
# Save swatches
# =========================
swatch_dir = os.path.join(output_dir, "swatches")
os.makedirs(swatch_dir, exist_ok=True)

swatch_size = 200
for i, (color, c) in enumerate(zip(palette, palette_counts), start=1):
    swatch = np.zeros((swatch_size, swatch_size, 3), dtype=np.uint8)
    swatch[:, :] = color
    Image.fromarray(swatch).save(
        os.path.join(
            swatch_dir,
            f"{base_name}_swatch_{i}_{color[0]}_{color[1]}_{color[2]}_n{int(c)}.png"
        )
    )

# =========================
# Save palette strip
# =========================
swatch_width = 120
swatch_height = 120
palette_strip = np.zeros(
    (swatch_height, swatch_width * len(palette), 3),
    dtype=np.uint8
)

for i, color in enumerate(palette):
    x0 = i * swatch_width
    x1 = (i + 1) * swatch_width
    palette_strip[:, x0:x1, :] = color

Image.fromarray(palette_strip).save(
    os.path.join(output_dir, f"{base_name}_palette_strip.png")
)

# =========================
# Summary figure
# =========================
fig = plt.figure(figsize=(13, 8))
gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 0.9], height_ratios=[1, 1])

ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[1, 0])
ax3 = fig.add_subplot(gs[:, 1])

ax1.imshow(img_array)
ax1.set_title("Original Image")
ax1.axis("off")

ax2.imshow(segmented_array)
ax2.set_title("Segmented With Real-Pixel Palette")
ax2.axis("off")

ax3.set_title("Selected Palette", pad=12)
ax3.set_xlim(0, 1)
ax3.set_ylim(0, len(palette))
ax3.axis("off")

for i, (color, c) in enumerate(zip(palette, palette_counts)):
    y = len(palette) - i - 0.85
    rect = plt.Rectangle(
        (0.05, y), 0.22, 0.7,
        color=color / 255.0,
        ec="black",
        lw=0.5
    )
    ax3.add_patch(rect)
    ax3.text(
        0.32,
        y + 0.35,
        f"RGB({color[0]}, {color[1]}, {color[2]})  n={int(c)}",
        va="center",
        ha="left",
        fontsize=10,
    )

plt.tight_layout()
plt.savefig(
    os.path.join(output_dir, f"{base_name}_palette_with_segmented.png"),
    dpi=200,
    bbox_inches="tight"
)
plt.show()
