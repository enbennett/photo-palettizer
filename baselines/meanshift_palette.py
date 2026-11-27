import os
import sys
from pathlib import Path
import colorsys

import numpy as np
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
from pillow_heif import register_heif_opener
from skimage.color import rgb2lab
from sklearn.cluster import MeanShift, estimate_bandwidth

register_heif_opener()

# =========================
# User settings
# =========================
# Pass an image on the command line, e.g. `python baselines/meanshift_palette.py examples/mizzou/mizzou.jpg`
image_path = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"   # works with .png, .jpg, .jpeg, .heic, etc.

# Sampling
sample_stride = 1

# Transparency handling
# Options:
#   "ignore"   -> transparent pixels do not affect palette and remain white in output
#   "white"    -> composite on white
#   "black"    -> composite on black
transparency_mode = "ignore"

# MeanShift settings
use_lab_for_meanshift = True          # recommended
snap_palette_to_real_pixels = True    # keeps final palette colors as actual image pixels

# Bandwidth:
#   - if set to None, estimate automatically from a subset of pixels
#   - lower -> more clusters
#   - higher -> fewer clusters
meanshift_bandwidth = 14

# Auto bandwidth estimation settings (used only if meanshift_bandwidth is None)
bandwidth_quantile = 0.12
bandwidth_n_samples = 2000
meanshift_bin_seeding = True
meanshift_cluster_all = True
meanshift_max_fit_pixels = 12000      # subsample for fitting if image is large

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
        img_rgb_pil = img.convert("RGB")
        img_rgb = np.array(img_rgb_pil)
        valid_mask = np.ones(img_rgb.shape[:2], dtype=bool)

    img_rgb_pil = Image.fromarray(img_rgb)
    return img_rgb_pil, img_rgb, valid_mask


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


def nearest_real_pixels_from_centers(centers_space: np.ndarray, pixels_rgb: np.ndarray, use_lab: bool):
    """
    Snap cluster centers to nearest real sampled pixels so final palette colors
    are actual colors from the image.
    """
    unique_pixels = np.unique(pixels_rgb, axis=0)

    if use_lab:
        unique_space = rgb_to_lab(unique_pixels)
    else:
        unique_space = unique_pixels.astype(np.float32)

    d2 = ((unique_space[:, None, :] - centers_space[None, :, :]) ** 2).sum(axis=2)
    nearest_idx = np.argmin(d2, axis=0)
    snapped = unique_pixels[nearest_idx]

    # De-duplicate if two centers snap to the same real color
    snapped_unique, first_idx = np.unique(snapped, axis=0, return_index=True)
    order = np.argsort(first_idx)
    snapped_unique = snapped_unique[order]

    return snapped_unique.astype(np.uint8)


def subsample_rows(arr: np.ndarray, max_rows: int, seed: int = 42) -> np.ndarray:
    if len(arr) <= max_rows:
        return arr
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(arr), size=max_rows, replace=False)
    return arr[idx]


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
# MeanShift palette extraction
# =========================
if use_lab_for_meanshift:
    sample_space_full = rgb_to_lab(sampled_pixels)
else:
    sample_space_full = sampled_pixels.astype(np.float32)

# Fit on a subset if needed (MeanShift can get slow)
sample_space_fit = subsample_rows(sample_space_full, meanshift_max_fit_pixels, seed=42)

# Estimate bandwidth if not given
if meanshift_bandwidth is None:
    est_n = min(bandwidth_n_samples, len(sample_space_fit))
    bandwidth = estimate_bandwidth(
        sample_space_fit,
        quantile=bandwidth_quantile,
        n_samples=est_n
    )
    if bandwidth <= 0:
        bandwidth = 10.0 if use_lab_for_meanshift else 20.0
else:
    bandwidth = meanshift_bandwidth

meanshift = MeanShift(
    bandwidth=bandwidth,
    bin_seeding=meanshift_bin_seeding,
    cluster_all=meanshift_cluster_all
)

meanshift.fit(sample_space_fit)
centers_space = meanshift.cluster_centers_

if centers_space is None or len(centers_space) == 0:
    raise ValueError("MeanShift failed to find any clusters.")

# Final palette: keep all discovered clusters
if snap_palette_to_real_pixels:
    palette = nearest_real_pixels_from_centers(
        centers_space=centers_space,
        pixels_rgb=sampled_pixels,
        use_lab=use_lab_for_meanshift
    )
else:
    if use_lab_for_meanshift:
        raise ValueError(
            "Direct LAB-to-RGB conversion is not implemented here. "
            "Set snap_palette_to_real_pixels=True or use_lab_for_meanshift=False."
        )
    palette = np.clip(np.round(centers_space), 0, 255).astype(np.uint8)

if len(palette) < 1:
    raise ValueError("No valid palette colors found after MeanShift.")

# Reassign sampled pixels cleanly to final palette
palette_lab = rgb_to_lab(palette)
sampled_pixels_lab = rgb_to_lab(sampled_pixels)

d2_sample = ((sampled_pixels_lab[:, None, :] - palette_lab[None, :, :]) ** 2).sum(axis=2)
sample_labels_final = np.argmin(d2_sample, axis=1)
palette_counts = np.bincount(sample_labels_final, minlength=len(palette))

# Sort palette by frequency first
freq_order = np.argsort(palette_counts)[::-1]
palette = palette[freq_order]
palette_counts = palette_counts[freq_order]

# Then rainbow order for display/output
rainbow_order = rainbow_sort_indices(palette)
palette = palette[rainbow_order]
palette_counts = palette_counts[rainbow_order]

print(f"Selected palette (MeanShift, bandwidth={bandwidth:.3f}, snapped to nearest real image pixels):")
print(f"Number of discovered colors: {len(palette)}")
for i, (color, c) in enumerate(zip(palette, palette_counts), start=1):
    print(f"{i}: RGB({color[0]}, {color[1]}, {color[2]})  n={int(c)}")

# =========================
# Segment full image
# =========================
palette_lab = rgb_to_lab(palette)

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
ax2.set_title("Segmented With MeanShift Palette")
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