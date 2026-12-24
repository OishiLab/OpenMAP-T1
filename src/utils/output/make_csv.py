from __future__ import annotations

import os
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd

LEVEL_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "level"))

LEVELS = (
    "Type1_Level5",
    "Type1_Level4",
    "Type1_Level3",
    "Type1_Level2",
    "Type1_Level1",
    "Type2_Level5",
    "Type2_Level4",
    "Type2_Level3",
    "Type2_Level2",
    "Type2_Level1",
)

# Frontal, central, and parietal sulci (external/internal), excluding the Sylvian fissure.
SULCUS_LABELS = (250, 251, 252, 253, 254, 255, 256, 257, 260, 261, 262, 263)
SYLVIAN_LABELS = (258, 259)


@lru_cache(maxsize=1)
def level_groups() -> dict[str, list[tuple[str, list[int]]]]:
    """level -> [(region name, [Type1_Level5 ids]), ...] in the order of Level_ROI_No.csv."""
    numbers = pd.read_csv(os.path.join(LEVEL_ROOT, "Level_ROI_No.csv"))
    names = pd.read_csv(os.path.join(LEVEL_ROOT, "Level_ROI_Name.csv"))
    groups = {}
    for level in LEVELS:
        members = defaultdict(list)
        region_names = defaultdict(list)
        for label, number, name in zip(numbers["Level5"], numbers[level], names[level]):
            members[number].append(int(label))
            if name not in region_names[number]:
                region_names[number].append(name)
        conflicts = {n: v for n, v in region_names.items() if len(v) > 1}
        if conflicts:
            raise ValueError(f"{level}: regions with the same number have different names in Level_ROI_Name.csv: {conflicts}")
        groups[level] = [(region_names[n][0], members[n]) for n in members]
    return groups


@lru_cache(maxsize=1)
def level_luts() -> dict[str, np.ndarray]:
    """level -> (281,) lookup table from the 280 labels to the region numbers of that level."""
    numbers = pd.read_csv(os.path.join(LEVEL_ROOT, "Level_ROI_No.csv"))
    luts = {}
    for level in LEVELS:
        lut = np.zeros(281, np.uint16)
        lut[numbers["Level5"].to_numpy()] = numbers[level].to_numpy()
        luts[level] = lut
    return luts


def _write_sylvian_ratio(counts: np.ndarray, output_dir: str, basename: str) -> None:
    sum_sulcus = int(counts[list(SULCUS_LABELS)].sum())
    sum_syl = int(counts[list(SYLVIAN_LABELS)].sum())
    ratio = sum_syl / sum_sulcus if sum_sulcus else None
    table = pd.DataFrame(
        {
            "SylvianRatio": [ratio],
            "SylvianFissure_L+R": [sum_syl],
            "Sulcus_L+R": [sum_sulcus],
            "SylvianRatio_Caluclation_Formula": ["(Sylvian Fissure L+R)/(Sulcus L+R)"],
            "Sulcus_L+R_Caluclation_Formula": ["(Frontal Sulcus LR)+(Central Sulcus LR)+(Parietal Sulcus LR)"],
        }
    )
    table.to_csv(os.path.join(output_dir, "csv", f"{basename}_SylvianRatio.csv"), index=False)


def _write_summary(level2: pd.Series, output_dir: str, basename: str) -> None:
    """Use the complete Type1 Level2 groups, including the Sylvian fissures in sulci."""
    icv = int(level2.sum())
    sulci = int(level2["Sulcus_L"] + level2["Sulcus_R"])
    ventricles = int(level2["Ventricle"])
    parenchyma = icv - sulci - ventricles - int(level2["Subarachnoid_Cisterns"])
    summary = {
        "ICV_mm3": icv,
        "BrainParenchyma_mm3": parenchyma,
        "Sulci_mm3": sulci,
        "Ventricles_mm3": ventricles,
    }
    pd.DataFrame([summary]).to_csv(os.path.join(output_dir, "csv", f"{basename}_Summary.csv"), index=False)


def make_csv(parcellation: np.ndarray, output_dir: str, basename: str) -> pd.DataFrame:
    """Regional volumes (mm³ on the 1 mm grid) for every hierarchy level: csv/<basename>_<level>.csv."""
    counts = np.bincount(parcellation.ravel(), minlength=281)[:281]
    os.makedirs(os.path.join(output_dir, "csv"), exist_ok=True)
    first = None
    for level, regions in level_groups().items():
        frame = pd.DataFrame([[int(counts[m].sum()) for _, m in regions]], columns=[name for name, _ in regions])
        frame.to_csv(os.path.join(output_dir, "csv", f"{basename}_{level}.csv"), index=False)
        if level == "Type1_Level2":
            _write_summary(frame.iloc[0], output_dir, basename)
        first = frame if first is None else first
    _write_sylvian_ratio(counts, output_dir, basename)
    return first
