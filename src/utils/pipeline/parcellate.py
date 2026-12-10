"""Multi-view 2.5D brain parcellation (142 classes for OpenMAP-T1, 139 classes for OpenMAP-T1c)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from utils.image import normalize
from utils.pipeline.infer import DIRECTION_VALUE, forward_plane


# Number of most likely classes kept per voxel and plane. Summing the top-K probabilities of the three planes
# instead of all classes gives the same label wherever the other classes are negligible, and avoids holding
# every class probability (about 6 GB for 142 classes on a 224^3 grid) in host memory.
TOPK = 10


def _num_classes(model: nn.Module, default: int = 142) -> int:
    dconv0 = getattr(model, "dconv0", None)
    if dconv0 is not None and hasattr(dconv0, "out_channels"):
        return int(dconv0.out_channels)
    return default


def parcellate(
    voxel: np.ndarray,
    model: nn.Module,
    device: torch.device,
    mode: str,
    n_classes: int | None = None,
    batch_size: int = 16,
    use_amp: bool = False,
    topk: int | None = TOPK,
):
    """2.5D inference along one plane. Returns the top-K (probabilities, class ids), or all probabilities if topk is None."""
    plane_key = mode.lower()
    if plane_key not in DIRECTION_VALUE:
        raise ValueError("mode must be one of {'Axial', 'Coronal', 'Sagittal'}")
    if n_classes is None:
        n_classes = _num_classes(model)
    return forward_plane(
        voxel.astype(np.float32, copy=False),
        model=model,
        device=device,
        n_classes=n_classes,
        direction=DIRECTION_VALUE[plane_key],
        batch_size=batch_size,
        use_amp=use_amp,
        binary=False,
        topk=topk,
    )


def _sum_topk_argmax(values: torch.Tensor, index: torch.Tensor, n_classes: int, chunk: int = 1 << 18) -> torch.Tensor:
    """Per voxel, add the candidate probabilities by class and return the best class.

    values: float16 (M, N) candidate probabilities, index: uint8 (M, N) their class ids (M = planes x K).
    """
    n = values.shape[1]
    labels = torch.empty(n, dtype=torch.int64)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        score = torch.zeros((stop - start, n_classes), dtype=torch.float32)
        score.scatter_add_(1, index[:, start:stop].T.long(), values[:, start:stop].T.float())
        labels[start:stop] = score.argmax(dim=1)
    return labels


def parcellation(
    voxel: np.ndarray,
    pnet: nn.Module,
    device: torch.device,
    mode: str = "t1",
    batch_size: int = 16,
    use_amp: bool = False,
) -> np.ndarray:
    """Perform full 3D brain parcellation across Coronal, Sagittal, and Axial planes."""
    n_classes = _num_classes(pnet)
    voxel = normalize(voxel, "parcellation", mode=mode)

    coronal = voxel.transpose(1, 2, 0)
    sagittal = voxel
    axial = voxel.transpose(2, 1, 0)

    # (plane volume, name, permutation from the plane's (slice, K, row, col) layout to (K, X, Y, Z))
    planes = (
        (coronal, "Coronal", (1, 3, 0, 2)),
        (sagittal, "Sagittal", (1, 0, 2, 3)),
        (axial, "Axial", (1, 3, 2, 0)),
    )
    values, index = [], []
    for plane, name, to_xyz in planes:
        top_values, top_index = parcellate(
            plane, pnet, device, name, n_classes=n_classes, batch_size=batch_size, use_amp=use_amp
        )
        values.append(top_values.permute(*to_xyz).reshape(TOPK, -1))
        index.append(top_index.permute(*to_xyz).reshape(TOPK, -1))
        del top_values, top_index
        if device.type == "cuda":
            torch.cuda.empty_cache()

    labels = _sum_topk_argmax(torch.cat(values), torch.cat(index), n_classes)
    return labels.reshape(voxel.shape).numpy()
