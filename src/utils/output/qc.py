"""Quality-control images: one axial slice of every step, overlaid on the N4-corrected image.

  qc/<basename>_qc.png          three panels side by side, written when the parcellation is done:
                                cropping box (yellow outline) | intracranial volume (blue) |
                                280 regions (Type1 Level5, left and right in the same colour)
                                (with --only-face-cropping / --only-skull-stripping: the panels so far)
  qc/<basename>_thickness.png   cortical thickness, 0-5 mm (with --thickness)

Every panel is the same axial slice of the 1 mm processing grid, through the centre found by the cropping
step, shown in neurological convention (anterior up, the right hemisphere on the right), at 2x size.
The images are composed with numpy and written as PNG with zlib in the background (no plotting library),
so they cost a few milliseconds per case.
"""

from __future__ import annotations

import colorsys
import os
import re
import struct
import zlib
from functools import lru_cache

import numpy as np
from scipy import ndimage

from utils.pipeline.labels import N_LABELS, load_label_space

SCALE = 2
YELLOW = np.array([255, 204, 0], np.float32)
BLUE = np.array([63, 167, 255], np.float32)
# matplotlib "magma" sampled at 9 points, for the thickness map
MAGMA = np.array(
    [[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122],
     [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191]], np.float32
)


def png_bytes(rgb: np.ndarray) -> bytes:
    """8-bit RGB array (H, W, 3) -> PNG file content."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + row.tobytes() for row in np.ascontiguousarray(rgb, dtype=np.uint8))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def write_png(rgb: np.ndarray, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(png_bytes(rgb))


@lru_cache(maxsize=1)
def label_colors() -> np.ndarray:
    """(281, 3) colour of every label; left and right labels of a region share a colour."""
    ls = load_label_space()
    keys: dict[str, int] = {}
    colors = np.zeros((N_LABELS + 1, 3), np.float32)
    for i in range(1, N_LABELS + 1):
        j = keys.setdefault(re.sub(r"_(L|R)(?=_|$)", "", ls.names[i]), len(keys))
        h = (j * 0.61803398875) % 1.0
        s = 0.55 + 0.35 * ((j * 7) % 5) / 4
        v = 0.75 + 0.25 * ((j * 3) % 4) / 3
        colors[i] = np.array(colorsys.hsv_to_rgb(h, s, v)) * 255
    return colors


class QCWriter:
    """Builds the QC images of one case from the processing-grid volumes."""

    def __init__(self, saver, output_dir: str, basename: str, image: np.ndarray, centre: np.ndarray) -> None:
        self.saver = saver
        self.dest = os.path.join(output_dir, "qc")
        self.basename = basename
        self.z = int(np.clip(round(float(centre[2])), 0, image.shape[2] - 1))
        g = self._slice(image).astype(np.float32)
        hi = float(np.percentile(g[g > 0], 99.5)) if (g > 0).any() else 1.0
        self.gray = np.repeat((np.clip(g / max(hi, 1e-6), 0, 1) * 255)[..., None], 3, axis=2)
        self.panels: list[np.ndarray] = []

    def _slice(self, volume: np.ndarray) -> np.ndarray:
        """Axial slice, anterior up, right hemisphere on the right, enlarged SCALE times."""
        s = np.rot90(np.asarray(volume[:, :, self.z]))
        return s.repeat(SCALE, 0).repeat(SCALE, 1)

    def _save(self, rgb: np.ndarray, name: str) -> None:
        path = os.path.join(self.dest, f"{self.basename}_{name}.png")
        self.saver.submit(write_png, np.clip(rgb, 0, 255).astype(np.uint8), path)

    def finish(self) -> None:
        """qc/<basename>_qc.png: the panels made so far, side by side (white gap between them)."""
        if not self.panels:
            return
        gap = np.full((self.gray.shape[0], 8, 3), 255, np.float32)
        row = [self.panels[0]]
        for p in self.panels[1:]:
            row += [gap, p]
        self._save(np.concatenate(row, axis=1), "qc")
        self.panels = []

    @staticmethod
    def _outline(mask: np.ndarray) -> np.ndarray:
        return mask & ~ndimage.binary_erosion(mask, iterations=SCALE)

    def cropping(self, box: np.ndarray) -> None:
        rgb = self.gray.copy()
        rgb[self._outline(self._slice(box).astype(bool))] = YELLOW
        self.panels.append(rgb)

    def stripping(self, icv: np.ndarray) -> None:
        m = self._slice(icv).astype(bool)
        rgb = self.gray.copy()
        rgb[m] = 0.65 * rgb[m] + 0.35 * BLUE
        rgb[self._outline(m)] = BLUE
        self.panels.append(rgb)

    def parcellated(self, labels: np.ndarray) -> None:
        lab = self._slice(labels).astype(np.intp)
        m = lab > 0
        rgb = self.gray.copy()
        rgb[m] = 0.3 * rgb[m] + 0.7 * label_colors()[lab[m]]
        self.panels.append(rgb)
        self.finish()

    def thickness(self, thickness: np.ndarray, vmax: float = 5.0) -> None:
        t = self._slice(thickness).astype(np.float32)
        m = t > 0
        x = np.clip(t[m] / vmax, 0, 1) * (len(MAGMA) - 1)
        i = np.minimum(x.astype(int), len(MAGMA) - 2)
        f = (x - i)[:, None]
        rgb = self.gray.copy()
        rgb[m] = (1 - f) * MAGMA[i] + f * MAGMA[i + 1]
        self._save(rgb, "thickness")
