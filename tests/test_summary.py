import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from utils.output.make_csv import make_csv


class SummaryTests(unittest.TestCase):
    def test_summary_matches_atlas_groups(self):
        # Each atlas label occurs once, plus background, a Sylvian fissure,
        # a choroid plexus label and an extra cistern voxel.
        labels = np.r_[np.arange(281), 258, 274, 279].astype(np.uint16).reshape(4, 71, 1)
        with tempfile.TemporaryDirectory() as folder:
            make_csv(labels, folder, "A")
            csv = Path(folder) / "csv"
            summary = pd.read_csv(csv / "A_Summary.csv")
            level1 = pd.read_csv(csv / "A_Type1_Level1.csv")
        self.assertEqual(summary.to_dict("records"), [{
            "ICV_mm3": 283,
            "BrainParenchyma_mm3": 244,
            "Sulci_mm3": 21,
            "Ventricles_mm3": 15,
        }])
        self.assertEqual(summary.at[0, "ICV_mm3"], level1.iloc[0].sum())
