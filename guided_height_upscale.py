#!/usr/bin/env python3
"""Texture-guided upscaling of a sparse grayscale height map.

Usage:
    python guided_height_upscale.py N path/to/height.png path/to/diffuse.png
    python guided_height_upscale.py N path/to/height.png path/to/diffuse.png --seed-correction

The optional --seed-correction flag softly feeds source-sample residuals back
into the reconstructed surface. Without the flag, the script keeps the
previous no-lattice behavior.

The diffuse image must be exactly N times larger than the height image in
both dimensions. The result is written next to the height image as
<height_name>_upscaled.png (16-bit grayscale PNG).

Dependencies:
    pip install numpy Pillow opencv-python scipy scikit-image

Method:
    1. Use valid non-zero original height samples as observations in the
       local regression, without inserting single-pixel hard overrides.
    2. Smooth the diffuse guide with an edge-preserving Kuwahara filter.
    3. Create SLIC superpixels and merge adjacent regions with similar colors.
    4. For every opaque output pixel, estimate height with a local weighted
       plane fit over nearby source samples. Samples across a guide-region
       boundary are rejected whenever same-region samples are available.
    5. Optionally estimate leave-one-out residuals at source samples and
       smoothly distribute those corrections over nearby output pixels.
    6. Force fully transparent diffuse pixels to height zero.

This is a 2.5D, image-guided reconstruction. It does not infer hidden 3D
geometry; visible color boundaries are used as proxies for possible depth
boundaries.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from skimage import color, graph, segmentation


# ---------------------------------------------------------------------------
# Tunable algorithm parameters
# ---------------------------------------------------------------------------

KUWAHARA_RADIUS_FACTOR = 0.50
SUPERPIXEL_SIZE_FACTOR = 3.0
SLIC_COMPACTNESS = 4.0
REGION_MERGE_THRESHOLD = 0.10

NEAREST_SEED_COUNT = 32
SPATIAL_SIGMA_IN_SOURCE_PIXELS = 3.0
COLOR_SIGMA = 0.16
PLANE_SLOPE_RIDGE = 0.01

# Soft source-sample correction settings. The sigma is expressed in source
# height-map pixels and is multiplied by N to get output-image pixels.
SEED_CORRECTION_SIGMA_IN_SOURCE_PIXELS = 1.25
SEED_CORRECTION_STRENGTH = 1.0

PROCESSING_BATCH_SIZE = 50_000


def load_height(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a height image as normalized float32 values and a validity mask."""
    image = Image.open(path)
    arr = np.asarray(image)

    height_alpha = None
    if arr.ndim == 2:
        gray = arr.astype(np.float32)
    elif arr.ndim == 3 and arr.shape[2] == 2:
        gray = arr[..., 0].astype(np.float32)
        height_alpha = arr[..., 1] > 0
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[..., :3].astype(np.float32)
        # Use standard luminance when the source is RGB rather than grayscale.
        gray = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        if arr.shape[2] >= 4:
            height_alpha = arr[..., 3] > 0
    else:
        raise ValueError(f"Unsupported height image shape: {arr.shape}")

    # Pillow may expose 16-bit grayscale PNG files as mode 'I' (int32 array).
    if image.mode.startswith("I;16") or image.mode == "I":
        value_max = 65535.0
    elif np.issubdtype(arr.dtype, np.integer):
        value_max = float(np.iinfo(arr.dtype).max)
    else:
        value_max = 1.0

    if value_max <= 0:
        raise ValueError("Could not determine the height image value range.")

    values = np.clip(gray / value_max, 0.0, 1.0).astype(np.float32)
    valid = np.ones(values.shape, dtype=bool)
    if height_alpha is not None:
        valid &= height_alpha

    return values, valid


def load_diffuse(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load diffuse RGB data and treat every non-zero alpha value as opaque."""
    rgba = np.asarray(Image.open(path).convert("RGBA"), dtype=np.uint8)
    rgb = rgba[..., :3].astype(np.float32) / 255.0
    alpha_mask = rgba[..., 3] > 0
    return rgb, alpha_mask


def rgb_to_normalized_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB to Lab and scale all channels to approximately [0, 1]."""
    lab = color.rgb2lab(np.clip(rgb, 0.0, 1.0)).astype(np.float32)
    lab[..., 0] /= 100.0
    lab[..., 1] = (lab[..., 1] + 128.0) / 255.0
    lab[..., 2] = (lab[..., 2] + 128.0) / 255.0
    return np.clip(lab, 0.0, 1.0).astype(np.float32)


def fill_transparent_guide_pixels(lab: np.ndarray, opaque: np.ndarray) -> np.ndarray:
    """Copy the nearest opaque color into transparent pixels before filtering."""
    if not np.any(opaque):
        raise ValueError("The diffuse image contains no pixels with alpha > 0.")

    if np.all(opaque):
        return lab

    nearest_indices = distance_transform_edt(
        ~opaque, return_distances=False, return_indices=True
    )
    filled = lab.copy()
    transparent = ~opaque
    filled[transparent] = lab[
        nearest_indices[0][transparent], nearest_indices[1][transparent]
    ]
    return filled


def kuwahara_filter(lab: np.ndarray, radius: int) -> np.ndarray:
    """Apply a four-quadrant Kuwahara filter to a float32 Lab image.

    Each quadrant mean and variance is calculated with OpenCV box filters.
    The mean from the lowest-variance quadrant is selected per output pixel.
    """
    if radius <= 0:
        return lab.copy()

    kernel_size = radius + 1
    # Each anchor selects one quadrant around the current pixel:
    # top-left, top-right, bottom-left and bottom-right.
    anchors = [
        (radius, radius),
        (0, radius),
        (radius, 0),
        (0, 0),
    ]

    means: list[np.ndarray] = []
    variances: list[np.ndarray] = []
    squared = lab * lab

    for anchor in anchors:
        mean = cv2.boxFilter(
            lab,
            ddepth=-1,
            ksize=(kernel_size, kernel_size),
            anchor=anchor,
            normalize=True,
            borderType=cv2.BORDER_REFLECT,
        )
        mean_square = cv2.boxFilter(
            squared,
            ddepth=-1,
            ksize=(kernel_size, kernel_size),
            anchor=anchor,
            normalize=True,
            borderType=cv2.BORDER_REFLECT,
        )
        variance = np.maximum(mean_square - mean * mean, 0.0).mean(axis=2)
        means.append(mean)
        variances.append(variance)

    variance_stack = np.stack(variances, axis=0)
    best_quadrant = np.argmin(variance_stack, axis=0)

    result = np.zeros_like(lab, dtype=np.float32)
    for index, mean in enumerate(means):
        selected = best_quadrant == index
        result[selected] = mean[selected]

    return result


def build_regions(guide_lab: np.ndarray, opaque: np.ndarray, scale: int) -> np.ndarray:
    """Create edge-aware zones using SLIC followed by color-based RAG merging."""
    height, width = opaque.shape
    approximate_segment_size = max(4.0, SUPERPIXEL_SIZE_FACTOR * scale)
    opaque_count = int(np.count_nonzero(opaque))
    target_segments = int(opaque_count / (approximate_segment_size ** 2))
    target_segments = max(1, min(max(8, target_segments), opaque_count))

    labels = segmentation.slic(
        guide_lab,
        n_segments=target_segments,
        compactness=SLIC_COMPACTNESS,
        start_label=0,
        mask=opaque,
        enforce_connectivity=True,
        convert2lab=False,
        channel_axis=-1,
    )

    # SLIC creates compact seed regions. Merge neighboring regions when their
    # mean guide colors are similar, avoiding artificial superpixel seams.
    rag = graph.rag_mean_color(guide_lab, labels, mode="distance")
    labels = graph.cut_threshold(
        labels, rag, thresh=REGION_MERGE_THRESHOLD, in_place=False
    )
    return labels.astype(np.int32, copy=False)


def collect_height_samples(
    height_values: np.ndarray,
    height_valid: np.ndarray,
    diffuse_opaque: np.ndarray,
    regions: np.ndarray,
    scale: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map each source height pixel to the center of its corresponding N x N cell."""
    source_h, source_w = height_values.shape
    target_h, target_w = diffuse_opaque.shape

    ys = np.arange(source_h, dtype=np.int32) * scale + scale // 2
    xs = np.arange(source_w, dtype=np.int32) * scale + scale // 2
    ys = np.minimum(ys, target_h - 1)
    xs = np.minimum(xs, target_w - 1)

    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    # A source value of exactly zero is treated as an invalid/missing height
    # observation, not as a real low-height sample. This prevents background
    # and zero-valued holes in the source map from leaking into opaque parts
    # of the upscaled diffuse image during local regression.
    height_nonzero = height_values > 0.0
    sample_valid = (
        height_valid
        & height_nonzero
        & diffuse_opaque[grid_y, grid_x]
    )

    seed_y = grid_y[sample_valid].astype(np.float32)
    seed_x = grid_x[sample_valid].astype(np.float32)
    seed_z = height_values[sample_valid].astype(np.float32)

    if seed_z.size == 0:
        raise ValueError(
            "No valid non-zero height samples remain. Check the source height "
            "map, its alpha channel, and the diffuse alpha channel."
        )

    seed_labels = regions[seed_y.astype(np.int32), seed_x.astype(np.int32)]
    return np.column_stack((seed_y, seed_x)), seed_z, seed_labels


def weighted_local_plane_fit(
    query_yx: np.ndarray,
    query_lab: np.ndarray,
    query_regions: np.ndarray,
    tree: cKDTree,
    seed_yx: np.ndarray,
    seed_z: np.ndarray,
    seed_labels: np.ndarray,
    seed_lab: np.ndarray,
    scale: int,
    exclude_seed_indices: np.ndarray | None = None,
    fallback_values: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate height with a color-aware local weighted linear regression.

    A local plane is fitted as:
        z = c + slope_x * dx + slope_y * dy

    Coordinates are expressed in source-height pixels, not upscaled pixels.
    Region membership acts as a barrier when at least one nearby sample belongs
    to the query pixel's region. If no such sample exists, the method falls
    back to the nearest spatial samples and still uses color-aware weights.
    """
    # When estimating the regression value at an observed source sample, use
    # one extra neighbor and exclude that sample itself. This leave-one-out
    # estimate makes the residual meaningful instead of trivially fitting
    # the observation against itself.
    extra_neighbour = 1 if exclude_seed_indices is not None else 0
    neighbour_count = min(NEAREST_SEED_COUNT + extra_neighbour, len(seed_z))
    result = np.empty(len(query_yx), dtype=np.float32)
    spatial_sigma = max(1.0, SPATIAL_SIGMA_IN_SOURCE_PIXELS * scale)

    for start in range(0, len(query_yx), PROCESSING_BATCH_SIZE):
        end = min(start + PROCESSING_BATCH_SIZE, len(query_yx))
        points = query_yx[start:end]
        point_lab = query_lab[start:end]
        point_regions = query_regions[start:end]

        distances, indices = tree.query(points, k=neighbour_count, workers=-1)
        if neighbour_count == 1:
            distances = distances[:, None]
            indices = indices[:, None]

        candidate_labels = seed_labels[indices]
        valid_neighbour = np.ones(indices.shape, dtype=bool)
        if exclude_seed_indices is not None:
            valid_neighbour &= indices != exclude_seed_indices[start:end, None]

        same_region = (candidate_labels == point_regions[:, None]) & valid_neighbour
        has_same_region = np.any(same_region, axis=1)
        allowed = np.where(has_same_region[:, None], same_region, valid_neighbour)

        candidate_lab = seed_lab[indices]
        color_distance = np.linalg.norm(
            candidate_lab - point_lab[:, None, :], axis=2
        )

        spatial_weight = np.exp(-0.5 * (distances / spatial_sigma) ** 2)
        color_weight = np.exp(-0.5 * (color_distance / COLOR_SIGMA) ** 2)
        weights = spatial_weight * color_weight * allowed.astype(np.float32)

        weight_sum = weights.sum(axis=1)
        # If color weights underflow, retain spatial weighting within the
        # selected region rather than producing NaNs or arbitrary values.
        bad_weights = weight_sum < 1e-12
        if np.any(bad_weights):
            fallback = spatial_weight * allowed.astype(np.float32)
            weights[bad_weights] = fallback[bad_weights]
            weight_sum = weights.sum(axis=1)

        candidate_z = seed_z[indices]
        safe_sum = np.maximum(weight_sum, 1e-12)
        weighted_mean = (weights * candidate_z).sum(axis=1) / safe_sum

        # Fit a local plane. dx/dy are measured in original height-map pixels.
        dx = (seed_yx[indices, 1] - points[:, None, 1]) / float(scale)
        dy = (seed_yx[indices, 0] - points[:, None, 0]) / float(scale)

        s0 = weight_sum
        sx = (weights * dx).sum(axis=1)
        sy = (weights * dy).sum(axis=1)
        sxx = (weights * dx * dx).sum(axis=1)
        syy = (weights * dy * dy).sum(axis=1)
        sxy = (weights * dx * dy).sum(axis=1)

        sz = (weights * candidate_z).sum(axis=1)
        sxz = (weights * dx * candidate_z).sum(axis=1)
        syz = (weights * dy * candidate_z).sum(axis=1)

        matrices = np.zeros((len(points), 3, 3), dtype=np.float32)
        rhs = np.zeros((len(points), 3), dtype=np.float32)

        matrices[:, 0, 0] = s0
        matrices[:, 0, 1] = sx
        matrices[:, 0, 2] = sy
        matrices[:, 1, 0] = sx
        matrices[:, 1, 1] = sxx
        matrices[:, 1, 2] = sxy
        matrices[:, 2, 0] = sy
        matrices[:, 2, 1] = sxy
        matrices[:, 2, 2] = syy

        rhs[:, 0] = sz
        rhs[:, 1] = sxz
        rhs[:, 2] = syz

        # Regularize only the slopes. This stabilizes fits with nearly
        # collinear samples without pulling the local height offset to zero.
        ridge = PLANE_SLOPE_RIDGE * np.maximum(s0, 1e-12)
        matrices[:, 1, 1] += ridge
        matrices[:, 2, 2] += ridge

        # Pixels with fewer than three usable samples use a weighted average.
        usable_count = np.count_nonzero(weights > 1e-8, axis=1)
        predicted = weighted_mean.copy()
        fit_rows = usable_count >= 3

        if np.any(fit_rows):
            try:
                coefficients = np.linalg.solve(
                    matrices[fit_rows], rhs[fit_rows, :, None]
                )[..., 0]
                plane_height = coefficients[:, 0]
                local_min = np.min(
                    np.where(weights[fit_rows] > 1e-8,
                             candidate_z[fit_rows], np.inf), axis=1
                )
                local_max = np.max(
                    np.where(weights[fit_rows] > 1e-8,
                             candidate_z[fit_rows], -np.inf), axis=1
                )
                # Prevent a local linear extrapolation from overshooting the
                # range actually supported by nearby source samples.
                plane_height = np.clip(plane_height, local_min, local_max)
                predicted[fit_rows] = plane_height
            except np.linalg.LinAlgError:
                # The weighted average is a safe fallback for singular fits.
                pass

        # If leave-one-out fitting has no other usable observation (for
        # example, a map containing only one valid sample), use the observed
        # value as the neutral fallback, which produces a zero residual.
        if fallback_values is not None:
            no_support = weight_sum < 1e-12
            predicted[no_support] = fallback_values[start:end][no_support]

        result[start:end] = np.clip(predicted, 0.0, 1.0)

    return result


def apply_soft_seed_correction(
    predicted: np.ndarray,
    query_yx: np.ndarray,
    query_lab: np.ndarray,
    query_regions: np.ndarray,
    residuals: np.ndarray,
    tree: cKDTree,
    seed_yx: np.ndarray,
    seed_labels: np.ndarray,
    seed_lab: np.ndarray,
    scale: int,
) -> np.ndarray:
    """Blend leave-one-out source residuals into the output with a smooth kernel.

    Each residual is (original source height - leave-one-out regression
    height). Nearby residuals are combined using Gaussian spatial weights,
    guide-color similarity, and the same region barrier as the main estimator.
    This avoids hard single-pixel overrides while still allowing source samples
    to correct local bias in the reconstructed surface.
    """
    neighbour_count = min(NEAREST_SEED_COUNT, len(residuals))
    sigma = max(1.0, SEED_CORRECTION_SIGMA_IN_SOURCE_PIXELS * scale)
    corrected = predicted.copy()

    for start in range(0, len(query_yx), PROCESSING_BATCH_SIZE):
        end = min(start + PROCESSING_BATCH_SIZE, len(query_yx))
        points = query_yx[start:end]
        point_lab = query_lab[start:end]
        point_regions = query_regions[start:end]

        distances, indices = tree.query(points, k=neighbour_count, workers=-1)
        if neighbour_count == 1:
            distances = distances[:, None]
            indices = indices[:, None]

        candidate_labels = seed_labels[indices]
        same_region = candidate_labels == point_regions[:, None]
        has_same_region = np.any(same_region, axis=1)
        allowed = np.where(has_same_region[:, None], same_region, True)

        candidate_lab = seed_lab[indices]
        color_distance = np.linalg.norm(
            candidate_lab - point_lab[:, None, :], axis=2
        )

        spatial_weight = np.exp(-0.5 * (distances / sigma) ** 2)
        color_weight = np.exp(-0.5 * (color_distance / COLOR_SIGMA) ** 2)
        weights = spatial_weight * color_weight * allowed.astype(np.float32)
        weight_sum = weights.sum(axis=1)

        # Preserve spatially nearby residuals if color weights underflow.
        bad_weights = weight_sum < 1e-12
        if np.any(bad_weights):
            fallback = spatial_weight * allowed.astype(np.float32)
            weights[bad_weights] = fallback[bad_weights]
            weight_sum = weights.sum(axis=1)

        safe_sum = np.maximum(weight_sum, 1e-12)
        local_residual = (weights * residuals[indices]).sum(axis=1) / safe_sum
        local_residual[weight_sum < 1e-12] = 0.0

        corrected[start:end] += SEED_CORRECTION_STRENGTH * local_residual

    return np.clip(corrected, 0.0, 1.0).astype(np.float32, copy=False)


def upscale_height(
    scale: int,
    height_path: Path,
    diffuse_path: Path,
    enable_seed_correction: bool = False,
) -> Path:
    """Run guided height reconstruction and save a 16-bit PNG."""
    height_values, height_valid = load_height(height_path)
    diffuse_rgb, diffuse_opaque = load_diffuse(diffuse_path)

    source_h, source_w = height_values.shape
    target_h, target_w = diffuse_opaque.shape

    expected_size = (source_w * scale, source_h * scale)
    actual_size = (target_w, target_h)
    if actual_size != expected_size:
        raise ValueError(
            "Diffuse dimensions do not match the requested integer scale. "
            f"Expected {expected_size[0]}x{expected_size[1]} pixels "
            f"(height width x N, height height x N), "
            f"but got {actual_size[0]}x{actual_size[1]}."
        )

    if not np.any(diffuse_opaque):
        raise ValueError("The diffuse image is fully transparent (alpha is zero).")

    print(f"[1/6] Loaded height map: {source_w}x{source_h}")
    print(f"[1/6] Loaded diffuse image: {target_w}x{target_h}; scale N={scale}")

    print("[2/5] Preparing the diffuse guide and applying Kuwahara filtering...")
    lab = rgb_to_normalized_lab(diffuse_rgb)
    lab = fill_transparent_guide_pixels(lab, diffuse_opaque)
    kuwahara_radius = max(1, int(round(scale * KUWAHARA_RADIUS_FACTOR)))
    guide_lab = kuwahara_filter(lab, kuwahara_radius)

    print("[3/5] Segmenting the guide into color-consistent regions...")
    regions = build_regions(guide_lab, diffuse_opaque, scale)

    print("[4/6] Collecting non-zero original Z samples and fitting local height planes...")
    seed_yx, seed_z, seed_labels = collect_height_samples(
        height_values,
        height_valid,
        diffuse_opaque,
        regions,
        scale,
    )
    seed_y = seed_yx[:, 0].astype(np.int32)
    seed_x = seed_yx[:, 1].astype(np.int32)
    seed_lab = guide_lab[seed_y, seed_x]

    query_y, query_x = np.nonzero(diffuse_opaque)
    query_yx = np.column_stack((query_y, query_x)).astype(np.float32)
    query_lab = guide_lab[query_y, query_x]
    query_regions = regions[query_y, query_x]

    tree = cKDTree(seed_yx)
    predicted = weighted_local_plane_fit(
        query_yx,
        query_lab,
        query_regions,
        tree,
        seed_yx,
        seed_z,
        seed_labels,
        seed_lab,
        scale,
    )

    if enable_seed_correction:
        print("[5/6] Computing leave-one-out residuals and applying soft source correction...")
        seed_regression = weighted_local_plane_fit(
            seed_yx,
            seed_lab,
            seed_labels,
            tree,
            seed_yx,
            seed_z,
            seed_labels,
            seed_lab,
            scale,
            exclude_seed_indices=np.arange(len(seed_z), dtype=np.int32),
            fallback_values=seed_z,
        )
        seed_residuals = seed_z - seed_regression
        predicted = apply_soft_seed_correction(
            predicted,
            query_yx,
            query_lab,
            query_regions,
            seed_residuals,
            tree,
            seed_yx,
            seed_labels,
            seed_lab,
            scale,
        )
        print(
            "      Residual range: "
            f"[{seed_residuals.min():+.5f}, {seed_residuals.max():+.5f}]"
        )
    else:
        print("[5/6] Soft source correction disabled; using no-lattice reconstruction.")

    output = np.zeros((target_h, target_w), dtype=np.float32)
    output[query_y, query_x] = predicted

    # Do not hard-overwrite individual source sample pixels: this would create
    # a regular lattice. Optional residual correction above distributes source
    # differences smoothly over nearby pixels instead.

    # The alpha rule is strict: alpha == 0 always maps to height == 0.
    output[~diffuse_opaque] = 0.0

    print("[6/6] Saving a 16-bit grayscale height map...")
    output_path = height_path.with_name(f"{height_path.stem}_upscaled.png")
    output_u16 = np.round(np.clip(output, 0.0, 1.0) * 65535.0).astype(np.uint16)
    Image.fromarray(output_u16).save(output_path)

    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Texture-guided integer-factor upscaling of a grayscale Z-buffer."
    )
    parser.add_argument("N", type=int, help="Integer upscale factor")
    parser.add_argument("height", type=Path, help="Path to the source height/Z-buffer PNG")
    parser.add_argument("diffuse", type=Path, help="Path to the upscaled RGBA/RGB diffuse PNG")
    parser.add_argument(
        "--seed-correction",
        action="store_true",
        help=(
            "Enable smooth residual correction from original non-zero height "
            "samples. Without this flag, use the previous no-lattice behavior."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.N < 1:
        print("Error: N must be a positive integer.", file=sys.stderr)
        return 2
    if not args.height.is_file():
        print(f"Error: height image not found: {args.height}", file=sys.stderr)
        return 2
    if not args.diffuse.is_file():
        print(f"Error: diffuse image not found: {args.diffuse}", file=sys.stderr)
        return 2

    try:
        output_path = upscale_height(
            args.N,
            args.height,
            args.diffuse,
            enable_seed_correction=args.seed_correction,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Done: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
