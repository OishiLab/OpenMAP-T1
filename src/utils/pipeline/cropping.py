"""Step 1, cropping: find the head box, whatever the field of view and the head position.

The 256^3 input is average-pooled to 2 mm (128^3) and the cropping model predicts the box around the
brain; its largest component with the holes filled is the box, and its centroid is the centre of
the next step.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from utils.pipeline.infer import CENTER, Runner, clean_mask, mask_centroid

SPACING = 2  # the cropping model works at 2 mm


def cropping(x: np.ndarray, runner: Runner) -> tuple[np.ndarray, np.ndarray]:
    """x: normalized 256^3 input -> (centre in 1 mm voxel coordinates, box as a 256^3 bool mask)."""
    f = SPACING
    small = F.avg_pool3d(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None, None], f)[0, 0].numpy()
    prob = runner.probabilities(small, {"crop": (0, 1, 2)})["crop"][1]
    mask = clean_mask((prob > 0.5).cpu().numpy())
    if not mask.any():  # should never happen; go on with the whole grid
        return np.full(3, CENTER), np.ones(x.shape, bool)
    centre = mask_centroid(mask) * f + (f - 1) / 2  # 2 mm voxel j covers 1 mm voxels fj .. fj+f-1
    box = mask.repeat(f, 0).repeat(f, 1).repeat(f, 2)
    return centre, box
