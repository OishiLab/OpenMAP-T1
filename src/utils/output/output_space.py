"""Writing the outputs, on the input grid ("native") and/or the 1 mm 256^3 processing grid ("conform").

Every output is computed on the processing grid. For the native space it is mapped onto the grid of the
N4-corrected input by nearest neighbour; the voxel correspondence is computed once per case
(`NativeMap`) and reused by every image. Files are compressed and written in background threads
(`Saver`), while the next steps run.
"""

from __future__ import annotations

import os
from concurrent.futures import Future, ThreadPoolExecutor

import nibabel as nib
import numpy as np

OUTPUT_SPACE_CHOICES = ("native", "conform", "both")


def spaces_to_save(output_space: str) -> tuple[str, ...]:
    if output_space == "both":
        return ("native", "conform")
    return (output_space,)


def output_subdir(base_subdir: str, space: str) -> str:
    if space == "conform":
        return os.path.join("conform", base_subdir)
    return base_subdir


def filename_suffix(space: str) -> str:
    if space == "conform":
        return "_1mm"
    return ""


def make_image(array: np.ndarray, affine: np.ndarray) -> nib.Nifti1Image:
    img = nib.Nifti1Image(array, affine)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    return img


def write_image(img: nib.Nifti1Image, path: str) -> None:
    """nib.save with the voxels in Fortran order in memory, the order of a NIfTI file. nibabel writes
    slice by slice, and gathering every slice from a C-ordered array takes far longer than compressing it.
    The file is the same."""
    nib.save(nib.Nifti1Image(np.asfortranarray(img.dataobj), img.affine, img.header), path)


class Saver:
    """Writes NIfTI files in background threads (gzip releases the GIL). `wait()` re-raises errors."""

    def __init__(self, workers: int = 8) -> None:
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.jobs: list[Future] = []

    def save(self, img: nib.Nifti1Image, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.jobs.append(self.pool.submit(write_image, img, path))

    def submit(self, fn, *args) -> None:
        """Run any writer function in the background (e.g. a PNG)."""
        self.jobs.append(self.pool.submit(fn, *args))

    def wait(self) -> None:
        jobs, self.jobs = self.jobs, []
        for job in jobs:
            job.result()

    def close(self) -> None:
        self.wait()
        self.pool.shutdown()


class NativeMap:
    """Nearest-neighbour correspondence from the processing grid (`data`) to the input grid (`odata`)."""

    def __init__(self, odata: nib.Nifti1Image, data: nib.Nifti1Image) -> None:
        self.shape = odata.shape[:3]
        self.affine = odata.affine
        m = np.linalg.inv(data.affine) @ odata.affine
        n = data.shape[:3]
        axes = [np.arange(s, dtype=np.float32) for s in self.shape]
        flat = np.zeros(self.shape, np.int32)
        valid = np.ones(self.shape, bool)
        stride = (n[1] * n[2], n[2], 1)
        for r in range(3):
            c = (
                m[r, 0] * axes[0][:, None, None]
                + m[r, 1] * axes[1][None, :, None]
                + m[r, 2] * axes[2][None, None, :]
                + m[r, 3]
            )
            c = np.floor(c + 0.5).astype(np.int32)  # nearest, as scipy.ndimage.map_coordinates(order=0)
            valid &= (c >= 0) & (c < n[r])
            flat += np.clip(c, 0, n[r] - 1) * stride[r]
        self.flat = flat
        self.valid = valid

    def __call__(self, array: np.ndarray) -> np.ndarray:
        out = np.asarray(array).ravel()[self.flat]
        out[~self.valid] = 0
        return out


def save_volume(saver, nmap, output_dir, subdir, basename, name, array, data, output_ext, output_space, dtype):
    """One image (computed on the processing grid) in the requested space(s)."""
    for space in spaces_to_save(output_space):
        values = nmap(array) if space == "native" else array
        affine = nmap.affine if space == "native" else data.affine
        path = os.path.join(output_dir, output_subdir(subdir, space), f"{basename}_{name}{filename_suffix(space)}{output_ext}")
        saver.save(make_image(values.astype(dtype), affine), path)


def save_relabeled_volumes(saver, nmap, output_dir, subdir, basename, labels, luts, data, output_ext, output_space):
    """One label image per lookup table in `luts` ({name: lut}), each lut[labels]. The labels are
    mapped to the output grid once and every table is applied to the mapped labels."""
    for space in spaces_to_save(output_space):
        values = nmap(labels) if space == "native" else labels
        affine = nmap.affine if space == "native" else data.affine
        dest = os.path.join(output_dir, output_subdir(subdir, space))
        for name, lut in luts.items():
            path = os.path.join(dest, f"{basename}_{name}{filename_suffix(space)}{output_ext}")
            saver.save(make_image(lut[values].astype(np.uint16, copy=False), affine), path)


def save_mask_and_masked(saver, nmap, output_dir, basename, suffix, mask, odata, data, output_ext, output_space):
    """<suffix>/<basename>_<suffix>_mask and <basename>_<suffix> (the image times the mask)."""
    for space in spaces_to_save(output_space):
        dest = os.path.join(output_dir, output_subdir(suffix, space))
        if space == "native":
            m = nmap(mask).astype(bool, copy=False)
            image, affine = np.asarray(odata.dataobj, dtype=np.float32), nmap.affine
        else:
            m = np.asarray(mask, bool)
            image, affine = np.asarray(data.dataobj, dtype=np.float32), data.affine
        tag = filename_suffix(space)
        saver.save(make_image(m.astype(np.uint16), affine), os.path.join(dest, f"{basename}_{suffix}_mask{tag}{output_ext}"))
        saver.save(make_image(image * m, affine), os.path.join(dest, f"{basename}_{suffix}{tag}{output_ext}"))
