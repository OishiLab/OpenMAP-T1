"""Step 3, parcellation: the 280 regions inside the ICV.

A 224^3 cube around the ICV centroid is masked by the ICV grown by 4 mm and re-normalized. The model
predicts 139 merged classes (all three planes) and the hemisphere (coronal and axial planes: a
sagittal slice cannot tell left from right). They are combined into the 280 labels inside the ICV
(the ICV outline is the stripping model's), and the sulci are split into external / internal parts.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from utils.pipeline.infer import Runner, put_cube, take_cube
from utils.pipeline.labels import load_label_space
from utils.pipeline.preprocessing import normalize_intensity
from utils.pipeline.sulci import split_sulci

SIZE = 224
MASK_MM = 4.0


def parcellation(x: np.ndarray, icv: np.ndarray, runner: Runner) -> np.ndarray:
    """x: normalized 256^3 input, icv: 256^3 bool -> 280 labels (256^3 uint16)."""
    ls = load_label_space()
    start = np.round(np.argwhere(icv).mean(0) - (SIZE - 1) / 2).astype(int)
    icv_c = take_cube(icv, start, SIZE)
    nz = np.argwhere(icv_c)
    lo = np.maximum(nz.min(0) - 2, 0)
    hi = np.minimum(nz.max(0) + 3, SIZE)

    # the ICV grown by MASK_MM (distance transform inside the box + margin only)
    m = int(np.ceil(MASK_MM)) + 1
    glo, ghi = np.maximum(lo - m, 0), np.minimum(hi + m, SIZE)
    grown = np.zeros_like(icv_c)
    gbox = tuple(slice(int(a), int(b)) for a, b in zip(glo, ghi))
    grown[gbox] = ndimage.distance_transform_edt(~icv_c[gbox]) <= MASK_MM
    x_c = normalize_intensity(take_cube(x, start, SIZE) * grown)

    probs = runner.probabilities(x_c, {"parc": (0, 1, 2), "hemi": (1, 2)}, (lo, hi))
    parc, hemi = probs["parc"], probs["hemi"]
    merged = parc.argmax(0)
    fg_class = parc[1:].argmax(0) + 1
    side = hemi[1:].argmax(0) + 1
    merged, fg_class, side = (t.cpu().numpy() for t in (merged, fg_class, side))
    del probs, parc, hemi

    inside = icv_c[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    merged = np.where(merged > 0, merged, fg_class)  # the ICV outline is the stripping model's
    labels_c = np.zeros((SIZE,) * 3, np.uint16)
    labels_c[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = np.where(inside, ls.compose(merged, side), 0)
    return split_sulci(put_cube(labels_c, start))
