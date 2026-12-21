"""Cortical thickness with ANTsPy (DiReCT / KellyKapowski), from the OpenMAP-T1 parcellation.

The 280 labels are turned into the three-class segmentation DiReCT expects:

  2 grey matter   cerebral cortex (Type1_Level2 CerebralCortex), without the hippocampus and fimbria
  3 white matter  every other brain label: cerebral white matter, deep grey matter, hippocampus,
                  fimbria, brainstem and cerebellum (the inner side of the cortex)
  1 CSF           sulci, Sylvian fissure, subarachnoid cisterns and ventricles

DiReCT runs on the 1 mm processing grid, cut to the brain. Its parameters are those of
antsCorticalThickness.sh (convergence [45,0.0,10], gradient step 0.025, smoothing 1.5, thickness prior
10 mm). The regional thickness is the mean over the grey-matter voxels of the region with a positive
thickness. It is written only for the levels that have cortical regions: Type1 Level2 (cerebral cortex) to
Level5. Type1 Level1 (telencephalon) and Type2 (cortex and white matter together) have no cortical regions.
In Type1 Level2 (CerebralCortex) and Level3 (Limbic), the hippocampus and fimbria are part of the region but
have no thickness, so these means are over the rest of the cortex.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from utils.output.make_csv import level_groups
from utils.pipeline.infer import mask_bounds
from utils.pipeline.labels import N_LABELS, load_label_space

CSF, GM, WM = 1, 2, 3
MARGIN = 5
NOT_CORTEX = ("Hippo_", "Fimbria_")
THICKNESS_LEVELS = ("Type1_Level5", "Type1_Level4", "Type1_Level3", "Type1_Level2")


def tissue_lut() -> np.ndarray:
    """(281,) 280 label -> 0 / CSF / GM / WM."""
    ls = load_label_space()
    lut = np.zeros(N_LABELS + 1, np.uint8)
    for i in range(1, N_LABELS + 1):
        level2, name = ls.level2[i], ls.names[i]
        if level2.startswith(("Sulcus", "Ventricle", "Subarachnoid_Cisterns")):
            lut[i] = CSF
        elif level2.startswith("CerebralCortex") and not name.startswith(NOT_CORTEX):
            lut[i] = GM
        else:
            lut[i] = WM
    return lut


def cortical_thickness(labels: np.ndarray, iterations: int = 45) -> np.ndarray:
    """labels: 280 labels on the 1 mm grid -> thickness in mm (0 outside the cortex), same grid."""
    import ants

    seg = tissue_lut()[labels]
    out = np.zeros(labels.shape, np.float32)
    if not (seg == GM).any() or not (seg == WM).any():
        return out
    lo, hi = mask_bounds(seg > 0)
    lo = np.maximum(lo - MARGIN, 0)
    hi = np.minimum(hi + MARGIN, labels.shape)
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    s = seg[box]
    s_img = ants.from_numpy(s.astype(np.float32))
    g_img = ants.from_numpy((s == GM).astype(np.float32))
    w_img = ants.from_numpy((s == WM).astype(np.float32))
    thick = ants.kelly_kapowski(s=s_img, g=g_img, w=w_img, its=f"{iterations},0.0,10", r=0.025, m=1.5, t=10, gm_label=GM, wm_label=WM)
    out[box] = thick.numpy().astype(np.float32) * (s == GM)
    return out


def make_thickness_csv(labels: np.ndarray, thickness: np.ndarray, output_dir: str, basename: str) -> pd.DataFrame:
    """csv/<basename>_Thickness_<level>.csv (Type1 Level2-5): mean cortical thickness (mm) of every cortical region."""
    cortex = (tissue_lut()[labels] == GM) & (thickness > 0)
    lab = labels[cortex].astype(np.int64)
    total = np.bincount(lab, weights=thickness[cortex], minlength=N_LABELS + 1)[: N_LABELS + 1]
    count = np.bincount(lab, minlength=N_LABELS + 1)[: N_LABELS + 1]
    gm_labels = set(np.flatnonzero(tissue_lut() == GM).tolist())
    os.makedirs(os.path.join(output_dir, "csv"), exist_ok=True)
    first = None
    for level in THICKNESS_LEVELS:
        regions = level_groups()[level]
        columns, values = [], []
        for name, members in regions:
            members = [m for m in members if m in gm_labels]
            if not members:
                continue
            n = count[members].sum()
            columns.append(name)
            values.append(round(float(total[members].sum() / n), 4) if n else np.nan)
        frame = pd.DataFrame([values], columns=columns)
        frame.to_csv(os.path.join(output_dir, "csv", f"{basename}_Thickness_{level}.csv"), index=False)
        first = frame if first is None else first
    return first
