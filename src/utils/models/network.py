"""2.5D U-Net of OpenMAP-T1: a stack of neighbouring slices in, one or more segmentation heads out.

Input channels = `n_slices` intensity slices + 1 constant channel that tells the plane
(sagittal / coronal / axial). Residual blocks with batch norm.
"""

from __future__ import annotations

import torch
import torch.nn as nn

PLANES = ("sagittal", "coronal", "axial")  # plane index = volume axis normal to the slice (RAS grid)
PLANE_VALUE = {"sagittal": 0.0, "coronal": -1.0, "axial": 1.0}


class ResBlock(nn.Module):
    def __init__(self, ch_in: int, ch_out: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(ch_in, ch_out, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch_out)
        self.conv2 = nn.Conv2d(ch_out, ch_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch_out)
        self.skip = nn.Identity() if ch_in == ch_out else nn.Sequential(nn.Conv2d(ch_in, ch_out, 1, bias=False), nn.BatchNorm2d(ch_out))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(h + self.skip(x))


class UNet25D(nn.Module):
    def __init__(self, n_slices: int, heads: dict[str, int], widths: tuple[int, ...] = (64, 128, 256, 512, 1024)) -> None:
        super().__init__()
        self.n_slices = n_slices
        self.heads = dict(heads)
        self.widths = tuple(widths)
        self.stem = ResBlock(n_slices + 1, widths[0])
        self.down = nn.ModuleList([ResBlock(widths[i], widths[i + 1]) for i in range(len(widths) - 1)])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList(
            [nn.ConvTranspose2d(widths[i + 1], widths[i], 2, stride=2) for i in reversed(range(len(widths) - 1))]
        )
        self.dec = nn.ModuleList([ResBlock(widths[i] * 2, widths[i]) for i in reversed(range(len(widths) - 1))])
        self.out = nn.ModuleDict({name: nn.Conv2d(widths[0], n, 1) for name, n in self.heads.items()})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.stem(x)
        skips = []
        for block in self.down:
            skips.append(h)
            h = block(self.pool(h))
        for up, dec in zip(self.up, self.dec):
            h = dec(torch.cat([up(h), skips.pop()], dim=1))
        return {name: conv(h) for name, conv in self.out.items()}


def build_model(config: dict) -> UNet25D:
    return UNet25D(config["n_slices"], config["heads"], tuple(config["widths"]))


def add_plane_channel(slices: torch.Tensor, plane: str) -> torch.Tensor:
    """(B, n_slices, H, W) -> (B, n_slices + 1, H, W)."""
    b, _, h, w = slices.shape
    plane_ch = torch.full((b, 1, h, w), PLANE_VALUE[plane], dtype=slices.dtype, device=slices.device)
    return torch.cat([slices, plane_ch], dim=1)
