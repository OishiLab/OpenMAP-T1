"""OpenMAP-T1c with one two-head network (PHNet): 139-class parcellation + left/right hemisphere map."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import binary_dilation

from utils.image import normalize
from utils.pipeline.infer import DIRECTION_VALUE, forward_plane
from utils.pipeline.parcellate import TOPK, _sum_topk_argmax

N_PARC = 139
N_HEMI = 3
HEMI_DILATE = 5


def _clean_hemisphere(fused: np.ndarray) -> np.ndarray:
    """Grow the left / right maps into each other so the parcellation never meets background."""
    left = binary_dilation(fused == 1, iterations=HEMI_DILATE).astype("int16")
    left[fused == 2] = 2
    right = binary_dilation(left == 2, iterations=HEMI_DILATE).astype("int16") * 2
    right[left == 1] = 1
    return right


def parcellation_hemisphere(
    voxel: np.ndarray,
    phnet: nn.Module,
    device: torch.device,
    mode: str = "t1c",
    batch_size: int = 16,
    use_amp: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (139-class parcellation, hemisphere map) from the coronal, sagittal and axial planes.

    Each head is softmax-normalised per plane. The parcellation head is fused over the planes by summing its
    top-K probabilities; the hemisphere head sums its 3-class probabilities.
    """
    voxel = normalize(voxel, "parcellation", mode=mode)
    # (plane volume, name, permutation from the plane's (slice, C, row, col) layout to (C, X, Y, Z))
    planes = (
        (voxel.transpose(1, 2, 0), "coronal", (1, 3, 0, 2)),
        (voxel, "sagittal", (1, 0, 2, 3)),
        (voxel.transpose(2, 1, 0), "axial", (1, 3, 2, 0)),
    )
    values, index = [], []
    hemi = torch.zeros((N_HEMI, *voxel.shape), dtype=torch.float32)
    for plane, name, to_xyz in planes:
        top_values, top_index, hemi_prob = forward_plane(
            plane.astype(np.float32, copy=False),
            model=phnet,
            device=device,
            n_classes=N_PARC + N_HEMI,
            direction=DIRECTION_VALUE[name],
            batch_size=batch_size,
            use_amp=use_amp,
            binary=False,
            topk=TOPK,
            heads=(N_PARC, N_HEMI),
        )
        values.append(top_values.permute(*to_xyz).reshape(TOPK, -1))
        index.append(top_index.permute(*to_xyz).reshape(TOPK, -1))
        hemi += hemi_prob.permute(*to_xyz)
        del top_values, top_index, hemi_prob
        if device.type == "cuda":
            torch.cuda.empty_cache()

    parc = _sum_topk_argmax(torch.cat(values), torch.cat(index), N_PARC).reshape(voxel.shape).numpy()
    separated = _clean_hemisphere(torch.argmax(hemi, dim=0).numpy().astype("int16"))
    return parc, separated
