import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from pillow_heif import register_heif_opener

register_heif_opener()

image_path = "FullSizeRender.HEIC"
n_colors = 6
resize_for_speed = None

min_pixels = 50          # ignore colors used fewer than this many pixels
prequantize_colors = 256 # number of candidate colors before final selection
n_common_keep = 2        # always keep this many most common colors

img = Image.open(image_path).convert("RGB")

if resize_for_speed is not None:
    img.thumbnail((resize_for_speed, resize_for_speed))

img_array = np.array(img)

# Step 1: reduce the number of candidate colors without averaging
reduced = img.quantize(colors=prequantize_colors, method=Image.Quantize.MEDIANCUT).convert("RGB")
reduced_array = np.array(reduced)

# Step 2: get unique candidate colors and how often they appear
colors, counts = np.unique(reduced_array.reshape(-1, 3), axis=0, return_counts=True)

# sort by frequency descending
order = np.argsort(counts)[::-1]
colors = colors[order]
counts = counts[order]

# Step 3: remove colors below minimum pixel count
keep = counts >= min_pixels
colors = colors[keep]
counts = counts[keep]

if len(colors) == 0:
    raise ValueError("No colors left after filtering. Lower min_pixels.")

# make sure we do not ask for more colors than remain
n_colors = min(n_colors, len(colors))
n_common_keep = min(n_common_keep, n_colors)

# Step 4: force in the most common colors first
selected = [colors[i] for i in range(n_common_keep)]

# Step 5: fill remaining slots with the most distinct colors
remaining_colors = colors[n_common_keep:]

while len(selected) < n_colors and len(remaining_colors) > 0:
    selected_array = np.array(selected)

    # Euclidean distance in RGB
    dists = np.sqrt(((remaining_colors[:, None, :] - selected_array[None, :, :]) ** 2).sum(axis=2))
    min_dists = dists.min(axis=1)

    # pick the candidate farthest from current selected set
    next_idx = np.argmax(min_dists)
    selected.append(remaining_colors[next_idx])
    remaining_colors = np.delete(remaining_colors, next_idx, axis=0)

palette = np.array(selected, dtype=np.uint8)

print("Selected palette RGB values:")
for i, color in enumerate(palette, start=1):
    print(f"{i}: RGB{tuple(color)}")

# Step 6: make segmented image by assigning each pixel to nearest palette color
pixels = img_array.reshape(-1, 3).astype(np.int16)
palette_int = palette.astype(np.int16)

dists = ((pixels[:, None, :] - palette_int[None, :, :]) ** 2).sum(axis=2)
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

# Save palette strip
swatch_width = 120
swatch_height = 120
palette_strip = np.zeros((swatch_height, swatch_width * len(palette), 3), dtype=np.uint8)

for i, color in enumerate(palette):
    x0 = i * swatch_width
    x1 = (i + 1) * swatch_width
    palette_strip[:, x0:x1, :] = color

Image.fromarray(palette_strip).save("palette_strip.png")

# Figure
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0, 0].imshow(img_array)
axes[0, 0].set_title("Original Image")
axes[0, 0].axis("off")

axes[1, 0].imshow(segmented_array)
axes[1, 0].set_title("Segmented Image")
axes[1, 0].axis("off")

axes[0, 1].imshow(palette_strip)
axes[0, 1].set_title("Selected Palette")
axes[0, 1].axis("off")

for i, color in enumerate(palette):
    x = i * swatch_width + swatch_width / 2
    axes[0, 1].text(
        x,
        swatch_height + 10,
        f"({color[0]}, {color[1]}, {color[2]})",
        ha="center",
        va="top",
        fontsize=9,
        color="black",
        clip_on=False
    )

axes[1, 1].axis("off")

plt.tight_layout()
plt.savefig("palette_with_segmented.png", dpi=200, bbox_inches="tight")
plt.show()