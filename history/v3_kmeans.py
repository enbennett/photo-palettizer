import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from pillow_heif import register_heif_opener

register_heif_opener()

image_path = "FullSizeRender.HEIC"
n_colors = 4
resize_for_speed = None

img = Image.open(image_path).convert("RGB")

if resize_for_speed is not None:
    img.thumbnail((resize_for_speed, resize_for_speed))

img_array = np.array(img)
pixels = img_array.reshape(-1, 3)

kmeans = KMeans(n_clusters=n_colors, random_state=0, n_init=10)
kmeans.fit(pixels)

palette = np.round(kmeans.cluster_centers_).astype(int)
labels = kmeans.labels_

counts = np.bincount(labels)
order = np.argsort(counts)[::-1]
palette = palette[order]
counts = counts[order]

# remap labels so segmented image matches sorted palette order
label_map = np.zeros(len(order), dtype=int)
for new_idx, old_idx in enumerate(order):
    label_map[old_idx] = new_idx
sorted_labels = label_map[labels]

print("Palette RGB values:")
for i, (color, count) in enumerate(zip(palette, counts), start=1):
    print(f"{i}: RGB{tuple(color)}  pixels={count}")

# segmented image
segmented_pixels = palette[sorted_labels]
segmented_img = segmented_pixels.reshape(img_array.shape).astype(np.uint8)
Image.fromarray(segmented_img).save("segmented_image.png")

# save individual swatches
os.makedirs("swatches", exist_ok=True)
swatch_size = 200

for i, color in enumerate(palette, start=1):
    swatch = np.zeros((swatch_size, swatch_size, 3), dtype=np.uint8)
    swatch[:, :] = color
    Image.fromarray(swatch).save(f"swatches/swatch_{i}_{color[0]}_{color[1]}_{color[2]}.png")

# combined palette strip with labels
swatch_width = 120
swatch_height = 120
text_height = 45

# palette strip only
palette_strip = np.zeros((swatch_height, swatch_width * n_colors, 3), dtype=np.uint8)

for i, color in enumerate(palette):
    x0 = i * swatch_width
    x1 = (i + 1) * swatch_width
    palette_strip[:, x0:x1, :] = color

Image.fromarray(palette_strip).save("palette_strip.png")

# palette with white space underneath for labels
palette_img = np.ones((swatch_height + text_height, swatch_width * n_colors, 3), dtype=np.uint8) * 255
palette_img[:swatch_height, :, :] = palette_strip

#Image.fromarray(palette_img).save("palette_with_labels_background.png")

# plot layout
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0, 0].imshow(img_array)
axes[0, 0].set_title("Original Image")
axes[0, 0].axis("off")

axes[1, 0].imshow(segmented_img)
axes[1, 0].set_title("K-Means Segmented Image")
axes[1, 0].axis("off")

axes[0, 1].imshow(palette_img)
axes[0, 1].set_title("Extracted Palette")
axes[0, 1].axis("off")

for i, color in enumerate(palette):
    x = i * swatch_width + swatch_width / 2
    y = swatch_height + text_height / 2
    axes[0, 1].text(
        x,
        y,
        f"({color[0]}, {color[1]}, {color[2]})",
        ha="center",
        va="center",
        fontsize=9,
        color="black"
    )

axes[0, 1].set_xlim(0, swatch_width * n_colors)
axes[0, 1].set_ylim(swatch_height + text_height, 0)

axes[1, 1].axis("off")

plt.tight_layout()
plt.savefig("palette_with_segmented.png", dpi=200, bbox_inches="tight")
plt.show()