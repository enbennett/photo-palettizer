import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from pillow_heif import register_heif_opener

register_heif_opener()

image_path = "FullSizeRender.HEIC"
n_colors = 6
resize_for_speed = None

img = Image.open(image_path).convert("RGB")

if resize_for_speed is not None:
    img.thumbnail((resize_for_speed, resize_for_speed))

img_array = np.array(img)

# Quantize without K-means averaging
pal_img = img.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT)
segmented_img = pal_img.convert("RGB")
segmented_array = np.array(segmented_img)

# Get palette colors actually used in the segmented image
palette, counts = np.unique(segmented_array.reshape(-1, 3), axis=0, return_counts=True)

# Sort by frequency
order = np.argsort(counts)[::-1]
palette = palette[order]
counts = counts[order]

print("Palette RGB values:")
for i, (color, count) in enumerate(zip(palette, counts), start=1):
    print(f"{i}: RGB{tuple(color)}  pixels={count}")

# Save segmented image
Image.fromarray(segmented_array).save("segmented_image.png")

# Save individual swatches
os.makedirs("swatches", exist_ok=True)
swatch_size = 200

for i, color in enumerate(palette, start=1):
    swatch = np.zeros((swatch_size, swatch_size, 3), dtype=np.uint8)
    swatch[:, :] = color
    Image.fromarray(swatch).save(f"swatches/swatch_{i}_{color[0]}_{color[1]}_{color[2]}.png")

# Save palette strip only
swatch_width = 120
swatch_height = 120
palette_strip = np.zeros((swatch_height, swatch_width * len(palette), 3), dtype=np.uint8)

for i, color in enumerate(palette):
    x0 = i * swatch_width
    x1 = (i + 1) * swatch_width
    palette_strip[:, x0:x1, :] = color

Image.fromarray(palette_strip).save("palette_strip.png")

# Plot original, segmented, and palette with RGB labels
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0, 0].imshow(img_array)
axes[0, 0].set_title("Original Image")
axes[0, 0].axis("off")

axes[1, 0].imshow(segmented_array)
axes[1, 0].set_title("Segmented Image")
axes[1, 0].axis("off")

axes[0, 1].imshow(palette_strip)
axes[0, 1].set_title("Extracted Palette")
axes[0, 1].axis("off")

for i, color in enumerate(palette):
    x = i * swatch_width + swatch_width / 2
    axes[0, 1].text(
        x,
        swatch_height + 15,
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