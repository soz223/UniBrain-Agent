"""Geometry and intensity rules used by the curated structural MRI delivery."""

import math

import numpy as np


def plan_grid(data, source_affine, *, center_mode='brain_center', fov_mode='fit',
              target_size=96, voxel_size=2.0, foreground_threshold=1e-6,
              margin_mm=2.0, spacing_step=0.05):
    """Plan geometry using native foreground; do not interpolate image data.

Coverage refers to native foreground voxel centers inside output voxel extents.
With fixed center, the required half-width is the largest foreground distance
from that center, NOT just half the bounding-box width.
"""
    if center_mode == 'brain_bbox_center':
        center_mode = 'brain_center'
    if center_mode not in {'image_center', 'brain_center'}:
        raise ValueError('center_mode must be image_center or brain_center')
    if fov_mode not in {'fit', 'fixed'}:
        raise ValueError('fov_mode must be fit or fixed')
    if int(target_size) != target_size or target_size < 2:
        raise ValueError('target_size must be an integer >= 2')
    if not all(np.isfinite(v) for v in (voxel_size, foreground_threshold, margin_mm, spacing_step)):
        raise ValueError('Geometry parameters must be finite')
    if voxel_size <= 0 or margin_mm < 0 or spacing_step <= 0 or foreground_threshold < 0:
        raise ValueError('Spacing/step must be positive; margin/threshold nonnegative')
    if data.ndim != 3 or not np.isfinite(data).all():
        raise ValueError('Expected a finite 3D skull-stripped T1 intensity image')
    affine = np.asarray(source_affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError('Invalid source affine')
    if not np.allclose(affine[3], [0, 0, 0, 1]) or abs(np.linalg.det(affine[:3, :3])) < 1e-12:
        raise ValueError('Source affine must be invertible and homogeneous')
    coords = np.asarray(np.nonzero(data > foreground_threshold))
    if coords.shape[1] == 0:
        raise ValueError('No foreground above the threshold')
    world = affine[:3, :3] @ coords + affine[:3, 3, None]
    lower, upper = world.min(axis=1), world.max(axis=1)
    image_center = affine[:3, :3] @ ((np.asarray(data.shape) - 1) / 2) + affine[:3, 3]
    brain_center = (lower + upper) / 2
    center = image_center if center_mode == 'image_center' else brain_center

    def make_grid(spacing):
        target = np.eye(4)
        target[:3, :3] = np.eye(3) * spacing
        target[:3, 3] = center - spacing * (target_size - 1) / 2
        indexes = (world - target[:3, 3, None]) / spacing
        retained = np.all((indexes >= -0.5) & (indexes <= target_size - 0.5), axis=0)
        return target, retained

    spacing = float(voxel_size)
    target, retained = make_grid(spacing)
    before = float(retained.mean())
    enlarged = not bool(retained.all())
    if enlarged:
        if fov_mode == 'fixed':
            raise ValueError('Fixed grid excludes %d/%d native foreground voxel centers; use fov_mode=fit or another grid.'
                             % (int((~retained).sum()), len(retained)))
        half_width = float(np.max(np.maximum(center - lower, upper - center)))
        needed = 2 * (half_width + margin_mm) / target_size
        spacing = max(spacing, math.ceil(needed / spacing_step) * spacing_step)
        target, retained = make_grid(spacing)
        if not retained.all():
            raise ValueError('Fit grid still excludes native foreground; refusing to save')
    return {
        'center_mode': center_mode, 'fov_mode': fov_mode,
        'target_shape': [int(target_size)] * 3, 'target_affine': target.tolist(),
        'base_voxel_size_mm': float(voxel_size), 'voxel_size_mm': [spacing] * 3,
        'field_of_view_mm': [float(target_size * spacing)] * 3,
        'center_world_mm': center.tolist(), 'source_image_center_world_mm': image_center.tolist(),
        'source_brain_bbox_center_world_mm': brain_center.tolist(),
        'foreground_bbox_min_mm': lower.tolist(), 'foreground_bbox_max_mm': upper.tolist(),
        'foreground_bbox_extent_mm': (upper - lower).tolist(),
        'foreground_threshold': float(foreground_threshold),
        'foreground_voxel_centers': int(len(retained)),
        'foreground_retained_before_fit': before,
        'foreground_retained_fraction': float(retained.mean()),
        'foreground_voxel_centers_outside': int((~retained).sum()),
        'fov_expanded': enlarged, 'fit_margin_per_side_mm': float(margin_mm),
        'spacing_step_mm': float(spacing_step),
    }


def normalize_native(data):
    """Match existing T1: native percentiles, float32 clipping and min-max."""
    if data.ndim != 3 or not np.isfinite(data).all():
        raise ValueError('Expected finite 3D native intensities')
    low, high = np.percentile(data, (1, 99))
    clipped = np.clip(data.astype(np.float32), np.float32(low), np.float32(high))
    minimum, maximum = float(clipped.min()), float(clipped.max())
    if maximum <= minimum:
        raise ValueError('No intensity range after native percentile clipping')
    denominator = np.float32(float(clipped.max() - clipped.min()) + 1e-8)
    normalized = (clipped - clipped.min()) / denominator
    return normalized, {'order': 'before_interpolation', 'percentiles': [1, 99],
                        'thresholds': [float(low), float(high)], 'clipped_min_max': [minimum, maximum],
                        'domain': 'all native voxels including background', 'epsilon': 1e-8}
