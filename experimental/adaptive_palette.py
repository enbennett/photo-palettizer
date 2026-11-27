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
# Pass an image on the command line, e.g. `python experimental/adaptive_palette.py examples/mizzou/mizzou.jpg`
image_path = sys.argv[1] if len(sys.argv) > 1 else "test0.jpg"   # works with .png, .jpg, .jpeg, .heic, etc.

# Adaptive tuning is always on for all palette parameters.
target_sample_pixels = 350_000

# Safety bounds for adaptive palette size.
min_palette_colors = 6
max_palette_colors = 18
min_final_palette_colors = 4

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


def clamp_int(value: float, low: int, high: int) -> int:
    return int(max(low, min(high, round(value))))


def clamp_float(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def auto_sample_stride(valid_count: int, target_count: int = 350_000) -> int:
    if valid_count <= 0:
        return 1
    return max(1, int(np.sqrt(valid_count / max(1, target_count))))


def compute_image_stats(sampled_pixels: np.ndarray, sampled_rgb: np.ndarray) -> dict[str, float]:
    n = sampled_pixels.shape[0]

    # Use at most 120k points for adaptation stats to keep overhead small.
    if n > 120_000:
        rng = np.random.default_rng(0)
        idx = rng.choice(n, size=120_000, replace=False)
        px = sampled_pixels[idx]
    else:
        px = sampled_pixels

    px_f = px.astype(np.float32) / 255.0

    hsv = np.array(
        [colorsys.rgb_to_hsv(c[0], c[1], c[2]) for c in px_f],
        dtype=np.float32,
    )
    sat = hsv[:, 1]
    val = hsv[:, 2]
    hue = hsv[:, 0]
    sat_mean = float(np.mean(sat))

    # Coarse diversity estimate.
    coarse = quantize_pixels((px_f * 255.0).astype(np.uint8), step=16)
    coarse_unique = np.unique(coarse, axis=0).shape[0]
    coarse_unique_ratio = float(coarse_unique / max(1, coarse.shape[0]))

    # Dominance estimate (largest coarse bin share).
    coarse_packed = ((coarse[:, 0].astype(np.uint32) << 16)
                     | (coarse[:, 1].astype(np.uint32) << 8)
                     | coarse[:, 2].astype(np.uint32))
    _, coarse_counts = np.unique(coarse_packed, return_counts=True)
    dominance_ratio = float(coarse_counts.max() / coarse.shape[0])

    # Texture estimate using gradient on a proxy luminance image.
    gray = (
        0.299 * sampled_rgb[:, :, 0].astype(np.float32)
        + 0.587 * sampled_rgb[:, :, 1].astype(np.float32)
        + 0.114 * sampled_rgb[:, :, 2].astype(np.float32)
    )
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    texture = float((dx.mean() + dy.mean()) * 0.5)
    texture_norm = clamp_float(texture / 24.0, 0.0, 1.0)

    # Hue spread stats (ignore near-neutrals for hue analysis).
    chroma_mask = sat >= 0.08
    if np.any(chroma_mask):
        hue_chroma = hue[chroma_mask]
        sat_chroma = sat[chroma_mask]
        hue_bins = 18
        hist = np.zeros(hue_bins, dtype=np.float64)
        bins = np.floor(hue_chroma * hue_bins).astype(np.int32) % hue_bins
        np.add.at(hist, bins, sat_chroma + 0.05)
        hist_sum = hist.sum()
        if hist_sum > 0:
            hist /= hist_sum
        nz = hist > 1e-12
        hue_entropy = float(-(hist[nz] * np.log(hist[nz])).sum() / np.log(hue_bins))
        dominant_hue_ratio = float(hist.max())
    else:
        hue_entropy = 0.0
        dominant_hue_ratio = 1.0

    uniq_norm = clamp_float(coarse_unique_ratio / 0.22, 0.0, 1.0)
    complexity = clamp_float(
        0.33 * uniq_norm + 0.27 * texture_norm + 0.20 * sat_mean + 0.20 * hue_entropy,
        0.0,
        1.0,
    )
    val_std = float(np.std(val))

    return {
        "sat_mean": sat_mean,
        "val_std": val_std,
        "coarse_unique_ratio": coarse_unique_ratio,
        "dominance_ratio": dominance_ratio,
        "texture_norm": texture_norm,
        "complexity": complexity,
        "hue_entropy": hue_entropy,
        "dominant_hue_ratio": dominant_hue_ratio,
    }


def tune_params_from_image(
    stats: dict[str, float],
    sampled_count: int,
    min_colors: int,
    max_colors: int,
) -> dict[str, float | int]:
    complexity = stats["complexity"]
    sat_mean = stats["sat_mean"]
    val_std = stats["val_std"]
    dominance = stats["dominance_ratio"]
    hue_entropy = stats["hue_entropy"]
    dominant_hue_ratio = stats["dominant_hue_ratio"]
    dominance_norm = clamp_float((dominance - 0.03) / 0.20, 0.0, 1.0)
    dominant_hue_norm = clamp_float((dominant_hue_ratio - 0.15) / 0.55, 0.0, 1.0)

    # Increase quantization if one hue family dominates to reduce oversplitting in that hue.
    quant_step_auto = clamp_int(
        6 + 6 * (1.0 - complexity) + 5 * dominant_hue_norm - 3 * hue_entropy,
        2,
        18,
    )

    # Let smaller color regions survive when one hue dominates.
    min_ratio = 0.00010 + 0.00028 * (1.0 - complexity) - 0.00004 * dominant_hue_norm
    min_pixels_auto = clamp_int(sampled_count * min_ratio, 8, 600)

    color_energy = clamp_float(0.65 * sat_mean + 0.35 * val_std, 0.0, 1.0)
    n_colors_score = clamp_float(
        0.30 * complexity
        + 0.32 * hue_entropy
        + 0.16 * color_energy
        + 0.12 * stats["texture_norm"]
        + 0.10 * (1.0 - dominance_norm),
        0.0,
        1.0,
    )
    n_colors_auto = clamp_int(
        min_colors + (max_colors - min_colors) * n_colors_score,
        min_colors,
        max_colors,
    )

    max_candidates_auto = clamp_int(
        900 + 2200 * complexity + 180 * n_colors_auto,
        900,
        10000,
    )

    # Push distinctness up for low-hue-entropy images (e.g., sea) to avoid homogeneous palettes.
    distinct_auto = clamp_float(
        0.56 + 0.16 * (1.0 - hue_entropy) + 0.12 * dominant_hue_norm + 0.08 * complexity,
        0.52,
        0.90,
    )
    common_auto = float(1.0 - distinct_auto)

    sep_auto = clamp_float(
        6.0 + 5.5 * (1.0 - hue_entropy) + 2.5 * dominant_hue_norm + 1.5 * sat_mean,
        5.0,
        16.0,
    )

    rainbow_sat_auto = clamp_float(0.05 + 0.05 * (1.0 - sat_mean), 0.04, 0.12)

    return {
        "n_colors": n_colors_auto,
        "quant_step": quant_step_auto,
        "min_pixels": min_pixels_auto,
        "max_candidates": max_candidates_auto,
        "distinctness_weight": distinct_auto,
        "commonness_weight": common_auto,
        "min_lab_separation": sep_auto,
        "rainbow_sat_threshold": rainbow_sat_auto,
        "hue_balance_strength": clamp_float(
            0.70 + 0.90 * dominant_hue_norm + 0.40 * (1.0 - hue_entropy),
            0.6,
            2.2,
        ),
        "lightness_coverage_strength": clamp_float(
            0.10 + 0.15 * (1.0 - stats["texture_norm"]) + 0.15 * (1.0 - hue_entropy),
            0.08,
            0.30,
        ),
        "tone_diversity_strength": clamp_float(
            0.10 + 0.55 * (1.0 - hue_entropy) + 0.10 * (1.0 - sat_mean),
            0.08,
            0.75,
        ),
    }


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


def segment_image_with_palette(
    img_array: np.ndarray,
    palette: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    palette_lab = rgb_to_lab(palette)

    # Map each unique RGB in the image once, then expand back.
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
    if valid_mask is None:
        visible_labels = labels
    else:
        visible_labels = labels[valid_mask.reshape(-1)]
    counts = np.bincount(visible_labels, minlength=len(palette)).astype(np.int64)
    segmented_array = palette[labels].reshape(img_array.shape)
    return labels, segmented_array, counts


def prune_similar_palette(
    palette: np.ndarray,
    counts: np.ndarray,
    min_lab_separation: float,
    hue_entropy: float,
    neutral_sat_threshold: float,
    min_keep: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    if len(palette) <= 1:
        return palette, counts, 0.0

    # Similarity pruning is judged in Lab space so distance better matches perception.
    palette_lab = rgb_to_lab(palette)
    palette_hsv = np.array(
        [colorsys.rgb_to_hsv(c[0] / 255.0, c[1] / 255.0, c[2] / 255.0) for c in palette],
        dtype=np.float32,
    )
    hue = palette_hsv[:, 0]
    sat = palette_hsv[:, 1]
    lightness = palette_lab[:, 0]
    neutral_mask = sat < neutral_sat_threshold
    hue_bins = (np.floor(hue * 12).astype(np.int32) % 12)
    low_cut = float(np.quantile(lightness, 0.20))
    high_cut = float(np.quantile(lightness, 0.80))

    similarity_threshold = clamp_float(
        0.92 * min_lab_separation + 4.0 * (1.0 - hue_entropy),
        8.0,
        18.0,
    )

    total = max(1, int(counts.sum()))
    order = np.argsort(counts)[::-1]
    keep: list[int] = []
    max_neutral_keep = clamp_int(1 + 2.5 * hue_entropy, 1, 3)
    max_hue_family_keep = clamp_int(2 + 2.0 * hue_entropy, 2, 4)

    for pos, idx in enumerate(order):
        if not keep:
            keep.append(int(idx))
            continue

        remaining_in_order = len(order) - pos
        if len(keep) + remaining_in_order <= min_keep:
            keep.append(int(idx))
            continue

        dists = np.linalg.norm(palette_lab[idx] - palette_lab[keep], axis=1)
        nearest_keep_idx = keep[int(np.argmin(dists))]
        nearest_dist = float(dists.min())

        is_dark = lightness[idx] <= low_cut
        is_bright = lightness[idx] >= high_cut
        have_dark = any(lightness[k] <= low_cut for k in keep)
        have_bright = any(lightness[k] >= high_cut for k in keep)

        support_ratio = float(counts[idx] / total)
        support_vs_nearest = float(counts[idx] / max(1, counts[nearest_keep_idx]))

        preserve_extreme = (is_dark and not have_dark) or (is_bright and not have_bright)
        preserve_support = support_ratio >= 0.16 and support_vs_nearest >= 0.65

        if neutral_mask[idx]:
            neutral_kept = sum(bool(neutral_mask[k]) for k in keep)
            if neutral_kept >= max_neutral_keep and not preserve_extreme:
                continue
        else:
            family_kept = sum((not neutral_mask[k]) and hue_bins[k] == hue_bins[idx] for k in keep)
            if family_kept >= max_hue_family_keep and not preserve_support:
                continue

        nearest_hue_dist = min(abs(float(hue[idx]) - float(hue[nearest_keep_idx])), 1.0 - abs(float(hue[idx]) - float(hue[nearest_keep_idx])))
        nearest_lightness_dist = abs(float(lightness[idx]) - float(lightness[nearest_keep_idx]))
        nearest_is_neutral = bool(neutral_mask[nearest_keep_idx])

        if neutral_mask[idx] and nearest_is_neutral:
            too_similar = nearest_dist < similarity_threshold * 1.20 or nearest_lightness_dist < 12.0
        elif (not neutral_mask[idx]) and (not nearest_is_neutral):
            same_hue_family = nearest_hue_dist < 0.075
            too_similar = nearest_dist < similarity_threshold * (1.10 if same_hue_family else 0.90)
            if same_hue_family and nearest_lightness_dist < 10.0:
                too_similar = True
        else:
            too_similar = nearest_dist < similarity_threshold * 0.85

        if too_similar and not (preserve_extreme or (preserve_support and not neutral_mask[idx])):
            continue

        keep.append(int(idx))

    keep = np.array(sorted(keep), dtype=np.int32)
    return palette[keep], counts[keep], similarity_threshold


# =========================
# Load image
# =========================
os.makedirs(output_dir, exist_ok=True)
base_name = sanitize_filename(Path(image_path).stem)

img, img_array, valid_mask = load_image_any_format(
    image_path,
    transparency_mode=transparency_mode
)

# Resolve effective sample stride.
valid_count = int(valid_mask.sum())
sample_stride_auto = auto_sample_stride(valid_count, target_sample_pixels)
sample_stride_eff = clamp_int(sample_stride_auto, 1, 64)

# Sample with stride
sampled_rgb = img_array[::sample_stride_eff, ::sample_stride_eff]
sampled_valid = valid_mask[::sample_stride_eff, ::sample_stride_eff]

sampled_pixels = sampled_rgb[sampled_valid]

if sampled_pixels.size == 0:
    raise ValueError("No visible pixels found. Check transparency handling.")

# Resolve adaptive effective parameters.
stats = compute_image_stats(sampled_pixels, sampled_rgb)
tuned = tune_params_from_image(
    stats=stats,
    sampled_count=sampled_pixels.shape[0],
    min_colors=min_palette_colors,
    max_colors=max_palette_colors,
)

n_colors_eff_target = int(tuned["n_colors"])
quant_step_eff = int(tuned["quant_step"])
min_pixels_eff = int(tuned["min_pixels"])
max_candidates_eff = int(tuned["max_candidates"])
min_lab_separation_eff = float(tuned["min_lab_separation"])
rainbow_sat_threshold_eff = float(tuned["rainbow_sat_threshold"])
distinctness_weight_eff = float(tuned["distinctness_weight"])
commonness_weight_eff = float(tuned["commonness_weight"])
hue_balance_strength_eff = float(tuned["hue_balance_strength"])
lightness_coverage_strength_eff = float(tuned["lightness_coverage_strength"])
tone_diversity_strength_eff = float(tuned["tone_diversity_strength"])

weight_sum = distinctness_weight_eff + commonness_weight_eff
if weight_sum <= 1e-9:
    distinctness_weight_eff, commonness_weight_eff = 0.7, 0.3
else:
    distinctness_weight_eff /= weight_sum
    commonness_weight_eff /= weight_sum

print("Effective parameters:")
print(f"  sample_stride={sample_stride_eff}")
print(f"  n_colors={n_colors_eff_target}")
print(f"  quant_step={quant_step_eff}")
print(f"  min_pixels={min_pixels_eff}")
print(f"  max_candidates={max_candidates_eff}")
print(
    "  weights="
    f"(distinctness={distinctness_weight_eff:.3f}, commonness={commonness_weight_eff:.3f})"
)
print(f"  min_lab_separation={min_lab_separation_eff:.2f}")
print(f"  rainbow_sat_threshold={rainbow_sat_threshold_eff:.3f}")
print(f"  hue_balance_strength={hue_balance_strength_eff:.2f}")
print(f"  lightness_coverage_strength={lightness_coverage_strength_eff:.2f}")
print(f"  tone_diversity_strength={tone_diversity_strength_eff:.2f}")
print("Adaptive stats:")
print(f"  complexity={stats['complexity']:.3f}")
print(f"  coarse_unique_ratio={stats['coarse_unique_ratio']:.3f}")
print(f"  texture_norm={stats['texture_norm']:.3f}")
print(f"  sat_mean={stats['sat_mean']:.3f}")
print(f"  dominance_ratio={stats['dominance_ratio']:.3f}")
print(f"  hue_entropy={stats['hue_entropy']:.3f}")
print(f"  dominant_hue_ratio={stats['dominant_hue_ratio']:.3f}")

# =========================
# Build candidate colors
# =========================
# Quantize first so photographs do not fragment into millions of exact colors
quantized_sampled_pixels = quantize_pixels(sampled_pixels, quant_step_eff)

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
keep = counts >= min_pixels_eff
q_packed = q_packed[keep]
rep_packed = rep_packed[keep]
counts = counts[keep]

if len(q_packed) == 0:
    raise ValueError(
        "No candidate colors left after filtering. Lower min_pixels or quant_step."
    )

if len(q_packed) > max_candidates_eff:
    q_packed = q_packed[:max_candidates_eff]
    rep_packed = rep_packed[:max_candidates_eff]
    counts = counts[:max_candidates_eff]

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

n_colors_eff = min(n_colors_eff_target, len(colors))

colors_lab = rgb_to_lab(colors)

# Frequency score
freq_score = np.log1p(counts.astype(np.float32))
freq_score /= (freq_score.max() + 1e-9)

# Candidate hue/lightness data for adaptive selection constraints.
colors_hsv = np.array(
    [colorsys.rgb_to_hsv(c[0] / 255.0, c[1] / 255.0, c[2] / 255.0) for c in colors],
    dtype=np.float32,
)
candidate_sats = colors_hsv[:, 1]
candidate_neutral = candidate_sats < rainbow_sat_threshold_eff
hue_bin_count = 18
candidate_hue_bins = (np.floor(colors_hsv[:, 0] * hue_bin_count).astype(np.int32) % hue_bin_count)
selected_hue_counts = np.zeros(hue_bin_count, dtype=np.float32)
selected_neutral_count = 0

candidate_L = colors_lab[:, 0]
candidate_C = np.sqrt(colors_lab[:, 1] ** 2 + colors_lab[:, 2] ** 2)
L_min = float(candidate_L.min())
L_max = float(candidate_L.max())
C_min = float(candidate_C.min())
C_max = float(candidate_C.max())
L_q_low = float(np.quantile(candidate_L, 0.18))
L_q_high = float(np.quantile(candidate_L, 0.82))

# =========================
# Hybrid palette selection
# =========================
selected_indices: list[int] = []
remaining_indices = list(range(len(colors)))

while len(selected_indices) < n_colors_eff and remaining_indices:
    rem_idx = np.array(remaining_indices, dtype=np.int32)

    remaining_lab = colors_lab[rem_idx]

    if selected_indices:
        selected_lab = colors_lab[selected_indices]
        dists = np.linalg.norm(
            remaining_lab[:, None, :] - selected_lab[None, :, :],
            axis=2,
        )
        min_dists = dists.min(axis=1)
        dist_score = min_dists / (min_dists.max() + 1e-9)
    else:
        # First pick: no selected colors yet, so use commonness only.
        min_dists = np.full(len(rem_idx), np.inf, dtype=np.float32)
        dist_score = np.zeros(len(rem_idx), dtype=np.float32)

    score = (
        distinctness_weight_eff * dist_score
        + commonness_weight_eff * freq_score[rem_idx]
    )

    # Penalize overusing already-selected hue families (for more palette spread).
    if selected_indices:
        rem_sat = candidate_sats[rem_idx]
        rem_bins = candidate_hue_bins[rem_idx]
        hue_penalty = np.ones(len(rem_idx), dtype=np.float32)
        chroma_mask = rem_sat >= rainbow_sat_threshold_eff
        hue_penalty[chroma_mask] = 1.0 / (
            1.0 + hue_balance_strength_eff * selected_hue_counts[rem_bins[chroma_mask]]
        )
        neutral_mask = ~chroma_mask
        if np.any(neutral_mask):
            hue_penalty[neutral_mask] *= 1.0 / (1.0 + 0.85 * selected_neutral_count)
        score *= hue_penalty

    # Encourage one darker and one brighter representative early in selection.
    if selected_indices:
        selected_L = candidate_L[selected_indices]
        need_dark = np.min(selected_L) > L_q_low
        need_bright = np.max(selected_L) < L_q_high
    else:
        need_dark = True
        need_bright = True

    if need_dark or need_bright:
        rem_L = candidate_L[rem_idx]
        light_bonus = np.zeros(len(rem_idx), dtype=np.float32)
        if need_dark:
            dark_bonus = np.clip((L_q_low - rem_L) / (L_q_low - L_min + 1e-9), 0.0, 1.0)
            light_bonus = np.maximum(light_bonus, dark_bonus)
        if need_bright:
            bright_bonus = np.clip((rem_L - L_q_high) / (L_max - L_q_high + 1e-9), 0.0, 1.0)
            light_bonus = np.maximum(light_bonus, bright_bonus)
        score += lightness_coverage_strength_eff * light_bonus

    # In low-hue-entropy images, push harder for separation in lightness/chroma,
    # not just hue-family spread.
    if selected_indices:
        rem_L = candidate_L[rem_idx]
        rem_C = candidate_C[rem_idx]
        sel_L = candidate_L[selected_indices]
        sel_C = candidate_C[selected_indices]
        tone_dists = np.sqrt(
            ((rem_L[:, None] - sel_L[None, :]) / max(1e-9, (L_max - L_min))) ** 2
            + ((rem_C[:, None] - sel_C[None, :]) / max(1e-9, (C_max - C_min + 1.0))) ** 2
        )
        tone_score = tone_dists.min(axis=1)
        tone_score = tone_score / (tone_score.max() + 1e-9)
        score += tone_diversity_strength_eff * tone_score

    if min_lab_separation_eff > 0 and selected_indices:
        score = np.where(min_dists >= min_lab_separation_eff, score, score * 0.35)

    next_pos = int(np.argmax(score))
    next_idx = int(rem_idx[next_pos])

    selected_indices.append(next_idx)
    if candidate_neutral[next_idx]:
        selected_neutral_count += 1
    else:
        selected_hue_counts[candidate_hue_bins[next_idx]] += 1.0
    remaining_indices.remove(next_idx)

palette = colors[selected_indices].astype(np.uint8)
labels, segmented_array, palette_counts = segment_image_with_palette(
    img_array,
    palette,
    valid_mask=valid_mask if transparency_mode == "ignore" else None,
)

# Final clean-up: drop near-duplicate swatches and allow the palette to shrink.
palette, _, post_similarity_threshold = prune_similar_palette(
    palette=palette,
    counts=palette_counts,
    min_lab_separation=min_lab_separation_eff,
    hue_entropy=stats["hue_entropy"],
    neutral_sat_threshold=rainbow_sat_threshold_eff,
    min_keep=min_final_palette_colors,
)

if len(palette) == 0:
    raise ValueError("Post-processing removed all palette colors.")

labels, segmented_array, palette_counts = segment_image_with_palette(
    img_array,
    palette,
    valid_mask=valid_mask if transparency_mode == "ignore" else None,
)
labels_2d = labels.reshape(img_array.shape[:2])

# Reorder selected palette into rainbow order for output and reindex labels/counts to match.
rainbow_order = rainbow_sort_indices(palette, sat_threshold=rainbow_sat_threshold_eff)
palette = palette[rainbow_order]
palette_counts = palette_counts[rainbow_order]

label_map = np.zeros(len(rainbow_order), dtype=np.uint16)
for new_idx, old_idx in enumerate(rainbow_order):
    label_map[old_idx] = new_idx
labels = label_map[labels]
labels_2d = labels.reshape(img_array.shape[:2])
segmented_array = palette[labels].reshape(img_array.shape)

print(f"  post_similarity_threshold={post_similarity_threshold:.2f}")
print(f"  final_palette_size={len(palette)}")
print("Selected palette (final colors are exact source pixels):")
for i, color in enumerate(palette, start=1):
    print(f"{i}: RGB({color[0]}, {color[1]}, {color[2]})")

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
row_height = 1.05
ax3.set_ylim(0, len(palette) * row_height)
ax3.axis("off")

for i, color in enumerate(palette):
    y = (len(palette) - i - 1) * row_height + 0.8
    rect = plt.Rectangle(
        (0.05, y), 0.32, 0.58,
        color=color / 255.0,
        ec="black",
        lw=0.5
    )
    ax3.add_patch(rect)
    ax3.text(
        0.05,
        y - 0.08,
        f"RGB({color[0]}, {color[1]}, {color[2]})",
        va="top",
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
