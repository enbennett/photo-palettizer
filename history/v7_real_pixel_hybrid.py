import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from pillow_heif import register_heif_opener
from skimage.color import rgb2lab

register_heif_opener()

image_path = "FullSizeRender.HEIC"
n_colors = 8

# Use stride-based sampling (not interpolation) so sampled pixels are still real image pixels.
sample_stride = 1
min_pixels = 40
max_candidates = 5000
n_common_keep = 1

# Hybrid scoring: higher distinctness_weight -> more spread palette.
distinctness_weight = 0.70
commonness_weight = 0.30
min_lab_separation = 8.0


def rgb_to_lab(rgb_array):
    rgb_float = rgb_array.astype(np.float32) / 255.0
    return rgb2lab(rgb_float.reshape(-1, 1, 3)).reshape(-1, 3).astype(np.float32)


img = Image.open(image_path).convert("RGB")
img_array = np.array(img)

sampled_array = img_array[::sample_stride, ::sample_stride]
sampled_pixels = sampled_array.reshape(-1, 3)

# Candidate colors are unique colors from real pixels only.
colors, counts = np.unique(sampled_pixels, axis=0, return_counts=True)

# Sort by frequency descending.
order = np.argsort(counts)[::-1]
colors = colors[order]
counts = counts[order]

# Drop tiny speck/noise colors.
keep = counts >= min_pixels
colors = colors[keep]
counts = counts[keep]

if len(colors) == 0:
    raise ValueError("No colors left after filtering. Lower min_pixels.")

if len(colors) > max_candidates:
    colors = colors[:max_candidates]
    counts = counts[:max_candidates]

n_colors = min(n_colors, len(colors))
n_common_keep = min(n_common_keep, n_colors)

colors_lab = rgb_to_lab(colors)

# Pre-normalized frequency score for hybrid selection.
freq_score = np.log1p(counts.astype(np.float32))
freq_score /= (freq_score.max() + 1e-9)

# Always keep top common colors first.
selected_indices = list(range(n_common_keep))
remaining_indices = list(range(n_common_keep, len(colors)))

# Fill remaining slots with high distinctness + meaningful prevalence.
while len(selected_indices) < n_colors and remaining_indices:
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

print("Selected palette (all colors are exact source pixels):")
for i, (color, c) in enumerate(zip(palette, palette_counts), start=1):
    #print(f"{i}: RGB({color[0]}, {color[1]}, {color[2]})  sampled_pixels={int(c)}")
    print(f"{i}: RGB({color[0]}, {color[1]}, {color[2]})")

# Segment full image to nearest selected palette color in Lab space.
palette_lab = rgb_to_lab(palette)
pixels = img_array.reshape(-1, 3)
labels = np.empty(pixels.shape[0], dtype=np.uint8)

chunk_size = 200000
for start in range(0, pixels.shape[0], chunk_size):
    end = min(start + chunk_size, pixels.shape[0])
    pix_lab = rgb_to_lab(pixels[start:end])
    d2 = ((pix_lab[:, None, :] - palette_lab[None, :, :]) ** 2).sum(axis=2)
    labels[start:end] = np.argmin(d2, axis=1).astype(np.uint8)

segmented_array = palette[labels].reshape(img_array.shape)
Image.fromarray(segmented_array).save("segmented_image.png")

# Save one segmented mask per palette color:
# pixels assigned to that color are painted with the palette color, everything else is white.
labels_2d = labels.reshape(img_array.shape[:2])
os.makedirs("segmented_masks", exist_ok=True)

for i, color in enumerate(palette):
    mask = labels_2d == i
    mask_img = np.full_like(img_array, 255, dtype=np.uint8)
    mask_img[mask] = color
    Image.fromarray(mask_img).save(
        f"segmented_masks/mask_{i+1}_{color[0]}_{color[1]}_{color[2]}.png"
    )

# Save swatches.
os.makedirs("swatches", exist_ok=True)
swatch_size = 200
for i, (color, c) in enumerate(zip(palette, palette_counts), start=1):
    swatch = np.zeros((swatch_size, swatch_size, 3), dtype=np.uint8)
    swatch[:, :] = color
    Image.fromarray(swatch).save(
        f"swatches/swatch_{i}_{color[0]}_{color[1]}_{color[2]}_n{int(c)}.png"
    )

# Save horizontal strip.
swatch_width = 120
swatch_height = 120
palette_strip = np.zeros((swatch_height, swatch_width * len(palette), 3), dtype=np.uint8)
for i, color in enumerate(palette):
    x0 = i * swatch_width
    x1 = (i + 1) * swatch_width
    palette_strip[:, x0:x1, :] = color
Image.fromarray(palette_strip).save("palette_strip.png")

# Figure summary.
fig = plt.figure(figsize=(13, 8))
gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 0.9], height_ratios=[1, 1])

ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[1, 0])
ax3 = fig.add_subplot(gs[:, 1])

ax1.imshow(img_array)
ax1.set_title("Original Image")
ax1.axis("off")

ax2.imshow(segmented_array)
ax2.set_title("Segmented With Exact-Pixel Palette")
ax2.axis("off")

ax3.set_title("Selected Palette", pad=12)
ax3.set_xlim(0, 1)
ax3.set_ylim(0, len(palette))
ax3.axis("off")

for i, (color, c) in enumerate(zip(palette, palette_counts)):
    y = len(palette) - i - 0.85
    rect = plt.Rectangle((0.05, y), 0.22, 0.7, color=color / 255.0, ec="black", lw=0.5)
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
plt.savefig("palette_with_segmented.png", dpi=200, bbox_inches="tight")
plt.show()
