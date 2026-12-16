"""2.5D inference shared by the three models, and small volume helpers.

Every slice of each plane is predicted from `n_slices` neighbouring slices (+ a plane channel), and
the class probabilities of the planes are averaged. Slices whose input window is entirely zero (outside
the head, or outside the brain once the image is masked) all have the same input: the network is run
once for them and the result is reused.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from utils.models.network import PLANES, UNet25D, add_plane_channel

GRID = 256  # conformed grid: 256^3 voxels of 1 mm
CENTER = (GRID - 1) / 2.0


class Runner:
    """Runs one 2.5D model over a cubic volume and averages the plane-wise probabilities."""

    def __init__(self, model: UNet25D, device: torch.device, batch_size: int = 16, amp: bool = True) -> None:
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.amp = amp and device.type == "cuda"
        self.k = model.n_slices

    def _forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.autocast("cuda", enabled=self.amp):
            return {h: o.float().softmax(1) for h, o in self.model(x).items()}

    @torch.inference_mode()
    def probabilities(
        self,
        volume: np.ndarray,
        head_planes: dict[str, tuple[int, ...]],
        box: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Mean probabilities over the planes of each head, inside `box` = (lo, hi) (default: everything).

        Returns head -> (C, *box size) tensor on the device."""
        n = volume.shape[0]
        lo, hi = (np.zeros(3, int), np.full(3, n)) if box is None else box
        lo, hi = np.asarray(lo, int), np.asarray(hi, int)
        size = tuple(int(b - a) for a, b in zip(lo, hi))
        half = self.k // 2
        v = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.float32)).to(self.device)
        many = torch.float16 if self.device.type == "cuda" else torch.float32
        acc = {
            h: torch.zeros((c, *size), device=self.device, dtype=many if c > 8 else torch.float32)
            for h, c in self.model.heads.items()
            if h in head_planes
        }
        for plane in sorted({p for ps in head_planes.values() for p in ps}):
            a, b = [ax for ax in range(3) if ax != plane]
            crop = (slice(None), slice(None), slice(int(lo[a]), int(hi[a])), slice(int(lo[b]), int(hi[b])))
            vp = F.pad(v.movedim(plane, 0), (0, 0, 0, 0, half, half))  # zeros beyond the volume, as in training
            views = {h: t.movedim(plane + 1, 1) for h, t in acc.items() if plane in head_planes[h]}
            nonzero = vp.flatten(1).amax(1) > 0
            window_nonzero = F.max_pool1d(nonzero.float()[None, None], self.k, stride=1)[0, 0] > 0  # (n,)
            indices = torch.arange(int(lo[plane]), int(hi[plane]), device=self.device)
            todo = indices[window_nonzero[indices]]
            blank = indices[~window_nonzero[indices]]
            for s in range(0, len(todo), self.batch_size):
                idx = todo[s : s + self.batch_size]
                x = vp[idx[:, None] + torch.arange(self.k, device=self.device)]  # (B, k, H, W)
                out = self._forward(add_plane_channel(x, PLANES[plane]).contiguous(memory_format=torch.channels_last))
                for h, view in views.items():
                    view.index_add_(1, idx - int(lo[plane]), out[h][crop].movedim(0, 1).to(view.dtype))
            if len(blank):
                zero = torch.zeros((1, self.k, *vp.shape[1:]), device=self.device)
                out = self._forward(add_plane_channel(zero, PLANES[plane]).contiguous(memory_format=torch.channels_last))
                for h, view in views.items():
                    view[:, blank - int(lo[plane])] += out[h][crop][0].to(view.dtype)[:, None]
        return {h: t / len(head_planes[h]) for h, t in acc.items()}


# ---------------------------------------------------------------------------------------------
# volume helpers


def largest_component(mask: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == sizes.argmax()


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Largest connected component with its holes filled (computed in the bounding box + 1 voxel)."""
    if not mask.any():
        return mask
    idx = np.argwhere(mask)
    box = tuple(slice(max(int(a) - 1, 0), int(b) + 2) for a, b in zip(idx.min(0), idx.max(0)))
    out = np.zeros_like(mask)
    out[box] = ndimage.binary_fill_holes(largest_component(mask[box]))
    return out


def shift_volume(volume: np.ndarray, shift, fill=0) -> np.ndarray:
    """Integer shift with `fill` coming in from the border."""
    n = volume.shape[0]
    out = np.full_like(volume, fill)
    src, dst = [], []
    for s in shift:
        s = int(s)
        if s >= 0:
            src.append(slice(0, n - s))
            dst.append(slice(s, n))
        else:
            src.append(slice(-s, n))
            dst.append(slice(0, n + s))
    out[tuple(dst)] = volume[tuple(src)]
    return out


def cube_slices(start: np.ndarray, size: int, n: int = GRID):
    """Slices (source in the n^3 volume, destination in the size^3 cube) of a cube starting at `start`."""
    src, dst = [], []
    for s in start:
        s = int(s)
        a, b = max(s, 0), min(s + size, n)
        src.append(slice(a, b))
        dst.append(slice(a - s, b - s))
    return tuple(src), tuple(dst)


def take_cube(volume: np.ndarray, start: np.ndarray, size: int) -> np.ndarray:
    out = np.zeros((size,) * 3, volume.dtype)
    src, dst = cube_slices(start, size, volume.shape[0])
    out[dst] = volume[src]
    return out


def put_cube(cube: np.ndarray, start: np.ndarray, n: int = GRID) -> np.ndarray:
    out = np.zeros((n,) * 3, cube.dtype)
    src, dst = cube_slices(start, cube.shape[0], n)
    out[src] = cube[dst]
    return out
