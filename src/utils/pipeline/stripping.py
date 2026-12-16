"""Step 2, skull stripping: the intracranial volume (ICV).

The image is cut at the cropping box grown by 20 mm and re-normalized, so that nothing far from the
head can mislead the model, then shifted so that the cropping centre is in the middle of the grid.
The ICV is the largest component of the prediction with its holes filled.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from utils.pipeline.infer import CENTER, Runner, clean_mask, shift_volume
from utils.pipeline.preprocessing import normalize_intensity

CUT_MM = 20.0


def grow_box(box: np.ndarray, mm: float) -> np.ndarray:
    """The cropping box grown by `mm` (distance transform on the 2 mm grid it was predicted on)."""
    small = box[::2, ::2, ::2]
    grown = ndimage.distance_transform_edt(~small, sampling=2.0) <= mm
    return grown.repeat(2, 0).repeat(2, 1).repeat(2, 2)


def stripping(x: np.ndarray, centre: np.ndarray, box: np.ndarray, runner: Runner) -> np.ndarray:
    """-> ICV as a 256^3 bool mask."""
    x = normalize_intensity(x * grow_box(box, CUT_MM))
    shift = np.round(CENTER - centre).astype(int)
    prob = runner.probabilities(shift_volume(x, shift), {"icv": (0, 1, 2)})["icv"][1]
    icv = shift_volume((prob > 0.5).cpu().numpy(), -shift, fill=False)
    return clean_mask(icv)
