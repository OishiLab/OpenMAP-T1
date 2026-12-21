"""External / internal parts of the frontal, central and parietal sulci.

The model predicts each of these sulci as one class; the split is the fixed geometric rule of
OpenMAP-T1c:

  1. the mid-sagittal plane is fitted to the boundary between the left and right labels,
  2. the volume frame is rotated so that this plane's normal is the x axis,
  3. a sulcal voxel is internal when, seen from the brain centroid in the x-z (left-right /
     inferior-superior) plane, it lies within 30 degrees of straight up and 5-100 mm away.

Only the coordinates of the sulcal voxels are rotated; the label volume itself is not resampled.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from utils.pipeline.infer import mask_bounds, mask_centroid
from utils.pipeline.labels import SIDE_LEFT, SIDE_RIGHT, load_label_space

WEDGE_DEG = 30.0
RADIUS_MM = (5.0, 100.0)


def midline_rotation(labels: np.ndarray, box: tuple[slice, ...]) -> tuple[np.ndarray, np.ndarray] | None:
    """(rotation, centre) that turn the fitted mid-sagittal plane's normal into the x axis,
    or None when the left / right boundary is too small to fit a plane."""
    side = load_label_space().to_side[labels[box]]
    boundary = (side == SIDE_LEFT) & ndimage.binary_dilation(side == SIDE_RIGHT, structure=np.ones((3, 3, 3)))
    coords = np.argwhere(boundary) + np.array([s.start for s in box])
    if len(coords) < 32:
        return None
    centre = coords.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov(coords - centre, rowvar=False))
    normal = vecs[:, 0]  # smallest spread = plane normal
    target = np.array([1.0, 0.0, 0.0])
    v = np.cross(normal, target)
    s, c = np.linalg.norm(v), float(normal @ target)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    rot = np.eye(3) + vx + vx @ vx * ((1 - c) / (s**2 + 1e-8))
    return rot, centre


def split_sulci(labels: np.ndarray) -> np.ndarray:
    """Give the internal label to the external-sulcus voxels inside the wedge (1 mm grid)."""
    ls = load_label_space()
    sulcal = ls.inter_of[labels] > 0
    if not sulcal.any():
        return labels
    brain_mask = labels > 0
    lo, hi = mask_bounds(brain_mask)
    box = tuple(slice(max(int(a) - 1, 0), int(b) + 1) for a, b in zip(lo, hi))
    frame = midline_rotation(labels, box)
    if frame is None:
        return labels
    rot, centre = frame
    pts = np.argwhere(sulcal)
    # position in the rotated frame: the original resampled with p = rot (o - c) + c, so o = rot^T (p - c) + c
    o = (pts - centre) @ rot + centre
    # the brain centroid as the original computed it (rot, not rot^T): kept for identical results
    brain = rot @ (mask_centroid(brain_mask) - centre) + centre
    dx, dz = o[:, 0] - brain[0], o[:, 2] - brain[2]
    radius = np.hypot(dx, dz)
    angle = np.degrees(np.arctan2(dx, dz))
    inside = (np.abs(angle) <= WEDGE_DEG) & (radius >= RADIUS_MM[0]) & (radius <= RADIUS_MM[1])
    out = labels.copy()
    p = pts[inside]
    out[p[:, 0], p[:, 1], p[:, 2]] = ls.inter_of[labels[p[:, 0], p[:, 1], p[:, 2]]]
    return out
