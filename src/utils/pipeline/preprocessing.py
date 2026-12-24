"""Preprocessing: canonical orientation -> N4 bias correction -> 256^3 grid at 1 mm -> intensity scaling.

This is the preprocessing of the training images; do not change it without retraining.
"""

from __future__ import annotations

import nibabel as nib
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from nibabel.affines import rescale_affine
from nibabel.orientations import axcodes2ornt, inv_ornt_aff, io_orientation, ornt_transform

from utils.pipeline.infer import GRID


def load_canonical(path: str) -> nib.Nifti1Image:
    """RAS+ image as float32, degenerate dimensions dropped."""
    img = nib.squeeze_image(nib.as_closest_canonical(nib.load(path)))
    if img.ndim != 3:
        raise ValueError(f"{path}: expected a 3D image, got shape {img.shape}")
    return nib.Nifti1Image(np.asarray(img.dataobj, dtype=np.float32), img.affine)


def n4_correct(img: nib.Nifti1Image) -> nib.Nifti1Image:
    """N4 bias field correction, fitted at 1/4 resolution inside a Li-threshold head mask."""
    data = np.asarray(img.dataobj, dtype=np.float32)
    sitk_img = sitk.GetImageFromArray(np.ascontiguousarray(data.transpose(2, 1, 0)))
    sitk_img.SetSpacing([float(z) for z in img.header.get_zooms()[:3]])
    head = sitk.LiThreshold(sitk.RescaleIntensity(sitk_img, 0, 255), 0, 1)
    shrink = 4
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.Execute(sitk.Shrink(sitk_img, [shrink] * 3), sitk.Shrink(head, [shrink] * 3))
    log_bias = corrector.GetLogBiasFieldAsImage(sitk_img)
    corrected = sitk.GetArrayFromImage(sitk_img / sitk.Exp(log_bias)).transpose(2, 1, 0)
    return nib.Nifti1Image(corrected.astype(np.float32), img.affine)


def conform_affine(img: nib.Nifti1Image, shape=(GRID,) * 3, zooms=(1.0, 1.0, 1.0)) -> np.ndarray:
    """The output affine of nibabel.processing.conform(img, shape, zooms, orientation="RAS")."""
    transform = ornt_transform(io_orientation(img.affine), axcodes2ornt("RAS"))
    reoriented_shape = tuple(int(img.shape[int(a)]) for a in np.argsort(transform[:, 0]))
    return rescale_affine(img.affine @ inv_ornt_aff(transform, img.shape), reoriented_shape, zooms, shape)


@torch.inference_mode()
def conform(img: nib.Nifti1Image, device: torch.device, n: int = GRID) -> nib.Nifti1Image:
    """Trilinear resampling onto the 256^3 1 mm RAS grid, on `device`.

    Same result as nibabel.processing.conform(img, (256,)*3, (1, 1, 1), order=1, orientation="RAS")
    (scipy, mode "constant": 0 outside the input) up to float32 rounding, in a fraction of the time."""
    affine = conform_affine(img, (n,) * 3)
    coord_dtype = torch.float32 if device.type == "mps" else torch.float64  # MPS has no float64
    m = torch.as_tensor(np.linalg.inv(img.affine) @ affine, device=device, dtype=coord_dtype)
    src = torch.as_tensor(np.asarray(img.dataobj, dtype=np.float32), device=device)
    shape = src.shape
    ax = torch.arange(n, device=device, dtype=m.dtype)
    out = torch.empty((n,) * 3, device=device)
    chunk = 64
    for i0 in range(0, n, chunk):  # chunks along the first axis bound the memory of the sampling grid
        i = ax[i0 : i0 + chunk]
        c = [m[r, 0] * i[:, None, None] + m[r, 1] * ax[None, :, None] + m[r, 2] * ax[None, None, :] + m[r, 3] for r in range(3)]
        inside = torch.ones_like(c[0], dtype=torch.bool)
        for r in range(3):
            inside &= (c[r] >= 0) & (c[r] <= shape[r] - 1)
        grid = torch.stack([2 * c[r] / max(shape[r] - 1, 1) - 1 for r in (2, 1, 0)], -1).float()
        v = F.grid_sample(src[None, None], grid[None], mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
        out[i0 : i0 + chunk] = torch.where(inside, v, 0.0)
    return nib.Nifti1Image(out.cpu().numpy(), affine)


def grow_mask(mask: np.ndarray, radius_voxels: float) -> np.ndarray:
    """Dilate a nonempty 3D mask by Euclidean distance on an isotropic grid."""
    if mask.all():  # The whole-grid cropping fallback has no boundary for Maurer.
        return mask.copy()
    # The signed map is nonpositive inside. Squared distances avoid square roots
    # and are exact integers at the 4- and 10-voxel radii used by the pipeline.
    image = sitk.GetImageFromArray(mask.astype(np.uint8))
    distance = sitk.SignedMaurerDistanceMap(
        image, insideIsPositive=False, squaredDistance=True, useImageSpacing=False
    )
    return sitk.GetArrayViewFromImage(distance) <= radius_voxels**2


def normalize_intensity(volume: np.ndarray) -> np.ndarray:
    """Scale so that the 99.5th percentile of the positive voxels is 1, then clip to [0, 2]."""
    v = np.asarray(volume, dtype=np.float32)
    v = np.where(np.isfinite(v), v, 0.0)
    np.maximum(v, 0.0, out=v)
    positive = v[v > 0]
    if positive.size == 0:
        return np.zeros_like(v)
    hi = float(np.percentile(positive, 99.5, overwrite_input=True))
    if hi <= 0:
        return np.zeros_like(v)
    v /= hi
    return np.clip(v, 0.0, 2.0, out=v)


def preprocessing(original: nib.Nifti1Image, device: torch.device, n4: bool = True):
    """
    Args:
        original: canonical float32 input image (`load_canonical`).
    Returns:
        odata: the N4-corrected image on the input grid (the "native" output space)
        data:  odata conformed to 256^3 at 1 mm (the processing grid)
        x:     the normalized network input on the processing grid
    """
    odata = n4_correct(original) if n4 else original
    data = conform(odata, device)
    x = normalize_intensity(np.asarray(data.dataobj))
    return odata, data, x
