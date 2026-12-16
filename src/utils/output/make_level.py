from __future__ import annotations

import numpy as np

from utils.output.make_csv import LEVELS, level_luts
from utils.output.output_space import save_relabeled_volumes


def create_parcellated_images(saver, nmap, labels, output_dir, basename, data, output_ext=".nii.gz", output_space="native"):
    """parcellated/<basename>_<level> for Type1 Level1-5 and Type2 Level1-5."""
    luts = {level: level_luts()[level] for level in LEVELS}
    labels = np.asarray(labels, np.uint16)
    save_relabeled_volumes(saver, nmap, output_dir, "parcellated", basename, labels, luts, data, output_ext, output_space)
