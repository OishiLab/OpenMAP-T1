"""The 280 labels and the classes the parcellation model predicts.

A 2.5D slice cannot tell left from right, so the parcellation model has two heads:

  * parcellation head: 139 classes = background + 138 regions, left / right merged and the
                       external / internal parts of the frontal, central and parietal sulci merged
  * hemisphere head  : 3 classes   = background, left, right

`LabelSpace.compose` turns (merged class, side) back into the 280 labels, giving the sulci their
external label; `split_sulci` (utils.pipeline.sulci) then gives the internal label to the sulcal
voxels near the vertex. Everything is derived from level/Level_ROI_Name.csv.
"""

from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

LEVEL_DIR = Path(__file__).resolve().parents[3] / "level"
N_LABELS = 280
SIDE_NONE, SIDE_LEFT, SIDE_RIGHT = 0, 1, 2
_SIDE_TOKEN = re.compile(r"_(L|R)(?=_|$)")
_PART_TOKEN = re.compile(r"_(Exter|Inter)$")  # external / internal part of a sulcus


def strip_side(name: str) -> str:
    return _SIDE_TOKEN.sub("", name)


def merged_key(name: str) -> str:
    """Name of the merged class: side and sulcus part removed."""
    return _PART_TOKEN.sub("", strip_side(name))


def side_of(name: str) -> int:
    m = _SIDE_TOKEN.search(name)
    if m is None:
        return SIDE_NONE
    return SIDE_LEFT if m.group(1) == "L" else SIDE_RIGHT


class LabelSpace:
    def __init__(self, names: list[str], level2: list[str]) -> None:
        self.names = names  # index = 280 label id (0 = background)
        self.level2 = level2  # Type1_Level2 with the side, index = 280 label id
        merged: dict[str, int] = {"background": 0}
        self.to_merged = np.zeros(N_LABELS + 1, np.int64)
        self.to_side = np.zeros(N_LABELS + 1, np.int64)
        for i in range(1, N_LABELS + 1):
            self.to_merged[i] = merged.setdefault(merged_key(names[i]), len(merged))
            self.to_side[i] = side_of(names[i])
        self.merged_names = list(merged)

        # external sulcus id -> internal id (else 0)
        self.inter_of = np.zeros(N_LABELS + 1, np.int64)
        for i in range(1, N_LABELS + 1):
            if names[i].endswith("_Exter"):
                self.inter_of[i] = names.index(names[i][: -len("_Exter")] + "_Inter")

        lut = np.zeros((len(merged), 3), np.int64)
        for i in range(1, N_LABELS + 1):
            m, s = self.to_merged[i], self.to_side[i]
            if names[i].endswith("_Inter"):
                continue  # a merged sulcus composes to its external label; split_sulci does the rest
            if s == SIDE_NONE:
                lut[m, :] = i  # midline structure: same label whatever the side
            else:
                lut[m, s] = i
        for m in range(1, len(merged)):
            if lut[m, 0] == 0:
                lut[m, 0] = lut[m, SIDE_LEFT]
        self.compose_lut = lut

    @property
    def n_merged(self) -> int:
        return len(self.merged_names)

    def compose(self, merged: np.ndarray, side: np.ndarray) -> np.ndarray:
        """(merged class, side 0/1/2) -> 280 label id."""
        return self.compose_lut[merged, side].astype(np.uint16)

    def ids_where_level2(self, predicate) -> np.ndarray:
        return np.array([i for i in range(1, N_LABELS + 1) if predicate(self.level2[i], self.names[i])], np.int64)


@lru_cache(maxsize=1)
def load_label_space() -> LabelSpace:
    names = ["background"] + [""] * N_LABELS
    level2 = ["background"] + [""] * N_LABELS
    with open(LEVEL_DIR / "Level_ROI_Name.csv") as f:
        for r in csv.DictReader(f):
            i = int(r["Level5"])
            names[i] = r["Type1_Level5"]
            level2[i] = r["Type1_Level2"]
    missing = [i for i in range(1, N_LABELS + 1) if not names[i]]
    if missing:
        raise ValueError(f"Level_ROI_Name.csv lacks labels {missing}")
    return LabelSpace(names, level2)
