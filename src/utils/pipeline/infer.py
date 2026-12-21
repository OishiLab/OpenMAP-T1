"""2.5D slice inference shared by cropping, stripping, parcellation, and hemisphere."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast

DIRECTION_VALUE = {
    "coronal": -1.0,
    "sagittal": 0.0,
    "axial": 1.0,
}


def _windows(padded: np.ndarray, slices: np.ndarray, direction: float | None) -> np.ndarray:
    """Stack slices (i-1, i, i+1) [+ direction] for each i in `slices` (indices into the unpadded volume)."""
    n_in = 3 if direction is None else 4
    batch = np.empty((len(slices), n_in, padded.shape[1], padded.shape[2]), dtype=np.float32)
    batch[:, 0] = padded[slices]
    batch[:, 1] = padded[slices + 1]
    batch[:, 2] = padded[slices + 2]
    if direction is not None:
        batch[:, 3] = direction
    return batch


def forward_plane(
    volume: np.ndarray,
    model: nn.Module,
    device: torch.device,
    *,
    n_classes: int,
    direction: float | None,
    batch_size: int = 16,
    use_amp: bool = False,
    binary: bool = False,
    topk: int | None = None,
    heads: tuple[int, int] | None = None,
):
    """Run a 2.5D network along axis 0. `volume` is (depth, height, width).

    Returns, per slice:
      - binary:      sigmoid probability, float32 tensor (depth, height, width)
      - topk=None:   softmax probabilities, float32 tensor (depth, n_classes, height, width)
      - heads=(n_a, n_b) with topk=K: for a two-head network, the topk output of the first head's softmax
                     (the first n_a channels) plus the second head's softmax probabilities, as a tuple
                     (float16, uint8, float32 (depth, n_b, height, width))
      - topk=K:      the K largest softmax probabilities and their class ids, as a tuple
                     (float16 tensor, uint8 tensor), each (depth, K, height, width). Selecting them on the
                     device avoids moving every class probability to the host.

    Slices whose 3-slice input window is entirely background (every value equals the volume minimum, as
    outside the brain after skull stripping) all have the same input, so the network is run once for them and
    that result is reused. While the device computes a batch, the host prepares the next one.
    """
    depth, height, width = volume.shape
    if binary:
        out = torch.empty((depth, height, width), dtype=torch.float32)
    elif heads is not None:
        out = (
            torch.empty((depth, topk, height, width), dtype=torch.float16),
            torch.empty((depth, topk, height, width), dtype=torch.uint8),
            torch.empty((depth, heads[1], height, width), dtype=torch.float32),
        )
    elif topk is not None:
        out = (
            torch.empty((depth, topk, height, width), dtype=torch.float16),
            torch.empty((depth, topk, height, width), dtype=torch.uint8),
        )
    else:
        out = torch.empty((depth, n_classes, height, width), dtype=torch.float32)

    def reduce(logits: torch.Tensor):
        if binary:
            return torch.sigmoid(logits)[:, 0].float()
        if heads is not None:
            probs_a = torch.softmax(logits[:, : heads[0]].float(), dim=1)
            values, index = probs_a.topk(topk, dim=1)
            return values.to(torch.float16), index.to(torch.uint8), torch.softmax(logits[:, heads[0] :].float(), dim=1)
        probs = torch.softmax(logits.float(), dim=1)
        if topk is None:
            return probs
        values, index = probs.topk(topk, dim=1)
        return values.to(torch.float16), index.to(torch.uint8)

    def store(where, result):
        if heads is not None:
            for k, r in enumerate(result):
                out[k][where] = r.cpu()
        elif topk is not None and not binary:
            out[0][where] = result[0].cpu()
            out[1][where] = result[1].cpu()
        else:
            out[where] = result.cpu()

    background = float(volume.min())
    padded = np.pad(volume, [(1, 1), (0, 0), (0, 0)], mode="constant", constant_values=background)
    empty = np.all(padded == background, axis=(1, 2))
    blank = empty[:-2] & empty[1:-1] & empty[2:]  # window (i-1, i, i+1) is all background
    todo = np.flatnonzero(~blank)
    chunks = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    if blank.any():
        chunks.append(None)  # one all-background window, shared by every blank slice

    amp = use_amp and device.type == "cuda"

    def build(chunk):
        if chunk is None:
            return _windows(np.full((3, height, width), background, dtype=np.float32), np.array([0]), direction)
        return _windows(padded, chunk, direction)

    blank_index = torch.from_numpy(np.flatnonzero(blank))
    with torch.inference_mode(), autocast("cuda", enabled=amp):
        batch = build(chunks[0]) if chunks else None
        for k, chunk in enumerate(chunks):
            result = reduce(model(torch.from_numpy(batch).to(device, non_blocking=True)))  # queued on the device
            batch = build(chunks[k + 1]) if k + 1 < len(chunks) else None  # next batch, built meanwhile
            if chunk is None:
                result = tuple(r[0] for r in result) if isinstance(result, tuple) else result[0]
                store(blank_index, result)
            else:
                store(torch.from_numpy(chunk), result)  # waits for the device, then copies back
    return out
