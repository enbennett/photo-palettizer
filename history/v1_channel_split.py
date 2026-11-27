from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pillow_heif import register_heif_opener

# install first:
# pip install pillow pillow-heif matplotlib numpy

register_heif_opener()

input_path = "FullSizeRender.HEIC"
output_dir = Path("rgb_channel_output")
output_dir.mkdir(exist_ok=True)

# load HEIC and convert to RGB
img = Image.open(input_path).convert("RGB")
img = np.array(img).astype(np.uint8)

# split channels
r = img[:, :, 0]
g = img[:, :, 1]
b = img[:, :, 2]

# make true grayscale channel images
Image.fromarray(r, mode="L").save(output_dir / "red_true_grayscale.png")
Image.fromarray(g, mode="L").save(output_dir / "green_true_grayscale.png")
Image.fromarray(b, mode="L").save(output_dir / "blue_true_grayscale.png")

# make colored isolated channel images
r_color = np.zeros_like(img)
g_color = np.zeros_like(img)
b_color = np.zeros_like(img)

r_color[:, :, 0] = r
g_color[:, :, 1] = g
b_color[:, :, 2] = b

Image.fromarray(r_color).save(output_dir / "red_isolated_color.png")
Image.fromarray(g_color).save(output_dir / "green_isolated_color.png")
Image.fromarray(b_color).save(output_dir / "blue_isolated_color.png")

# procreate-style recombine using screen blend
rf = r_color.astype(np.float32) / 255.0
gf = g_color.astype(np.float32) / 255.0
bf = b_color.astype(np.float32) / 255.0

recombined = 1 - (1 - rf) * (1 - gf)
recombined = 1 - (1 - recombined) * (1 - bf)
recombined = (recombined * 255).clip(0, 255).astype(np.uint8)

Image.fromarray(img).save(output_dir / "original.png")
Image.fromarray(recombined).save(output_dir / "procreate_style_recombined.png")

# preview figure
fig, axes = plt.subplots(2, 4, figsize=(14, 8))

axes[0, 0].imshow(img)
axes[0, 0].set_title("Original")
axes[0, 0].axis("off")

axes[0, 1].imshow(r, cmap="gray", vmin=0, vmax=255)
axes[0, 1].set_title("True Red")
axes[0, 1].axis("off")

axes[0, 2].imshow(g, cmap="gray", vmin=0, vmax=255)
axes[0, 2].set_title("True Green")
axes[0, 2].axis("off")

axes[0, 3].imshow(b, cmap="gray", vmin=0, vmax=255)
axes[0, 3].set_title("True Blue")
axes[0, 3].axis("off")

axes[1, 0].imshow(r_color)
axes[1, 0].set_title("Red Layer")
axes[1, 0].axis("off")

axes[1, 1].imshow(g_color)
axes[1, 1].set_title("Green Layer")
axes[1, 1].axis("off")

axes[1, 2].imshow(b_color)
axes[1, 2].set_title("Blue Layer")
axes[1, 2].axis("off")

axes[1, 3].imshow(recombined)
axes[1, 3].set_title("Procreate-Style Recombined")
axes[1, 3].axis("off")

plt.tight_layout()
plt.savefig(output_dir / "preview_grid.png", dpi=200, bbox_inches="tight")
plt.show()