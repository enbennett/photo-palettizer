import numpy as np
from PIL import Image
from pillow_heif import register_heif_opener

register_heif_opener()

# change this to your file
img = np.array(Image.open("FullSizeRender.HEIC").convert("RGB")).astype(np.uint8)

r = img[:, :, 0]
g = img[:, :, 1]
b = img[:, :, 2]

# ------------------------
# 1. TRUE ISOLATED RGB
# ------------------------
r_true = np.zeros_like(img)
g_true = np.zeros_like(img)
b_true = np.zeros_like(img)

r_true[:, :, 0] = r
g_true[:, :, 1] = g
b_true[:, :, 2] = b

Image.fromarray(r_true).save("red_true.png")
Image.fromarray(g_true).save("green_true.png")
Image.fromarray(b_true).save("blue_true.png")

# ------------------------
# 2. WHITE-TINTED RGB
# ------------------------
r_white = np.zeros_like(img)
g_white = np.zeros_like(img)
b_white = np.zeros_like(img)

r_white[:, :, 0] = 255
r_white[:, :, 1] = 255 - r
r_white[:, :, 2] = 255 - r

g_white[:, :, 0] = 255 - g
g_white[:, :, 1] = 255
g_white[:, :, 2] = 255 - g

b_white[:, :, 0] = 255 - b
b_white[:, :, 1] = 255 - b
b_white[:, :, 2] = 255

Image.fromarray(r_white).save("red_white_tinted.png")
Image.fromarray(g_white).save("green_white_tinted.png")
Image.fromarray(b_white).save("blue_white_tinted.png")

# ------------------------
# 3. SOFT-TINTED RGB
# ------------------------
alpha = 0.35  # raise this for stronger tint

r_soft = ((1 - alpha) * img + alpha * r_white).clip(0, 255).astype(np.uint8)
g_soft = ((1 - alpha) * img + alpha * g_white).clip(0, 255).astype(np.uint8)
b_soft = ((1 - alpha) * img + alpha * b_white).clip(0, 255).astype(np.uint8)

Image.fromarray(r_soft).save("red_soft_tinted.png")
Image.fromarray(g_soft).save("green_soft_tinted.png")
Image.fromarray(b_soft).save("blue_soft_tinted.png")