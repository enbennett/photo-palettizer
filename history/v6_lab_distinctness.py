import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from pillow_heif import register_heif_opener
from skimage.color import rgb2lab

register_heif_opener()

image_path = "FullSizeRender.HEIC"
n_colors = 6
resize_for_speed = None

min_pixels = 50
prequantize_colors = 100
n_common_keep = 1

img = Image.open(image_path).convert("RGB")

if resize_for_speed is not None:
    img.thumbnail((resize_for_speed, resize_for_speed))

img_array = np.array(img)

# Reduce candidate colors without averaging
reduced = img.quantize(colors=prequantize_colors, method=Image.Quantize.MEDIANCUT).convert("RGB")
reduced_array = np.array(reduced)

# Get unique candidate colors and counts
colors, counts = np.unique(reduced_array.reshape(-1, 3), axis=0, return_counts=True)

# Sort by frequency
order = np.argsort(counts)[::-1]
colors = colors[order]
counts = counts[order]

# Remove colors below minimum pixel count
keep = counts >= min_pixels
colors = colors[keep]
counts = counts[keep]

if len(colors) == 0:
    raise ValueError("No colors left after filtering. Lower min_pixels.")

n_colors = min(n_colors, len(colors))
n_common_keep = min(n_common_keep, n_colors)

# Convert candidate colors to Lab
colors_float = colors.astype(np.float32) / 255.0
colors_lab = rgb2lab(colors_float.reshape(-1, 1, 3)).reshape(-1, 3)

# Keep top most common colors first
selected_indices = list(range(n_common_keep))

# Fill remaining with most distinct colors in Lab space
remaining_indices = [i for i in range(len(colors)) if i not in selected_indices]

while len(selected_indices) < n_colors and len(remaining_indices) > 0:
    selected_lab = colors_lab[selected_indices]
    remaining_lab = colors_lab[remaining_indices]

    dists = np.sqrt(((remaining_lab[:, None, :] - selected_lab[None, :, :]) ** 2).sum(axis=2))
    min_dists = dists.min(axis=1)

    next_idx_in_remaining = np.argmax(min_dists)
    selected_indices.append(remaining_indices[next_idx_in_remaining])
    remaining_indices.pop(next_idx_in_remaining)

palette = colors[selected_indices].astype(np.uint8)

print("Selected palette RGB values:")
for i, color in enumerate(palette, start=1):
    print(f"{i}: RGB({color[0]}, {color[1]}, {color[2]})")

# Segment original image by nearest palette color in Lab space
pixels = img_array.reshape(-1, 3).astype(np.float32) / 255.0
pixels_lab = rgb2lab(pixels.reshape(-1, 1, 3)).reshape(-1, 3)

palette_float = palette.astype(np.float32) / 255.0
palette_lab = rgb2lab(palette_float.reshape(-1, 1, 3)).reshape(-1, 3)

dists = np.sqrt(((pixels_lab[:, None, :] - palette_lab[None, :, :]) ** 2).sum(axis=2))
labels = np.argmin(dists, axis=1)

segmented_array = palette[labels].reshape(img_array.shape).astype(np.uint8)
Image.fromarray(segmented_array).save("segmented_image.png")

# Save individual swatches
os.makedirs("swatches", exist_ok=True)
swatch_size = 200

for i, color in enumerate(palette, start=1):
    swatch = np.zeros((swatch_size, swatch_size, 3), dtype=np.uint8)
    swatch[:, :] = color
    Image.fromarray(swatch).save(f"swatches/swatch_{i}_{color[0]}_{color[1]}_{color[2]}.png")

# Save horizontal palette strip too
swatch_width = 120
swatch_height = 120
palette_strip = np.zeros((swatch_height, swatch_width * len(palette), 3), dtype=np.uint8)

for i, color in enumerate(palette):
    x0 = i * swatch_width
    x1 = (i + 1) * swatch_width
    palette_strip[:, x0:x1, :] = color

Image.fromarray(palette_strip).save("palette_strip.png")

# Plot figure: original, segmented, and vertical palette list
fig = plt.figure(figsize=(13, 8))
gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 0.9], height_ratios=[1, 1])

ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[1, 0])
ax3 = fig.add_subplot(gs[:, 1])

ax1.imshow(img_array)
ax1.set_title("Original Image")
ax1.axis("off")

ax2.imshow(segmented_array)
ax2.set_title("Segmented Image")
ax2.axis("off")

ax3.set_title("Selected Palette", pad=12)
ax3.set_xlim(0, 1)
ax3.set_ylim(0, len(palette))
ax3.axis("off")

for i, color in enumerate(palette):
    y = len(palette) - i - 0.85

    # swatch
    rect = plt.Rectangle((0.05, y), 0.22, 0.7, color=color / 255.0, ec="black", lw=0.5)
    ax3.add_patch(rect)

    # rgb text
    ax3.text(
        0.32,
        y + 0.35,
        f"RGB({color[0]}, {color[1]}, {color[2]})",
        va="center",
        ha="left",
        fontsize=11
    )

plt.tight_layout()
plt.savefig("palette_with_segmented.png", dpi=200, bbox_inches="tight")
plt.show()