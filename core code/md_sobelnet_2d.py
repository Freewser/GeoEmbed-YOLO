import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups_for_cpg(channels, cpg):
    """Number of groups for a requested channels-per-group."""
    cpg = max(1, int(cpg))
    if channels % cpg == 0:
        return channels // cpg
    for g in range(min(channels, cpg), 0, -1):
        if channels % g == 0:
            return channels // g
    return 1


class Sobel2D(nn.Module):
    """2D Sobel edge perception."""

    def __init__(self, channels, cpg=4, eps=1e-6):
        super().__init__()
        if channels != int(channels) or channels < 1:
            raise ValueError(
                f"channels must be a positive integer, got {channels!r}"
            )
        if not eps > 0:
            raise ValueError(f"eps must be strictly positive, got {eps!r}")
        self.channels = int(channels)
        self.cpg = max(1, int(cpg))
        self.groups = _groups_for_cpg(self.channels, self.cpg)
        self.cpg_effective = self.channels // self.groups
        self.eps = eps
        gx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        gy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])
        self.register_buffer(
            "gx_kernel", gx.view(1, 1, 3, 3).repeat(self.channels, 1, 1, 1)
        )
        self.register_buffer(
            "gy_kernel", gy.view(1, 1, 3, 3).repeat(self.channels, 1, 1, 1)
        )
        self.intensity_correct = nn.Conv2d(
            self.channels, self.channels, 3, padding=1, groups=self.groups
        )
        self.direction_correct = nn.Conv2d(
            self.channels, self.channels, 3, padding=1, groups=self.groups
        )
        self.fuse = nn.Conv2d(2 * self.channels, self.channels, 1)
        self.softplus = nn.Softplus()
        self.tanh = nn.Tanh()

    def forward(self, x):
        if x.dim() != 4 or x.shape[1] != self.channels:
            raise ValueError(
                "Sobel2D expects a (B, C, H, W) tensor with "
                f"C = {self.channels}, got shape {tuple(x.shape)}"
            )
        dx = F.conv2d(x, self.gx_kernel, padding=1, groups=self.channels)
        dy = F.conv2d(x, self.gy_kernel, padding=1, groups=self.channels)
        intensity = torch.sqrt(dx * dx + dy * dy + self.eps)
        direction = torch.atan2(dx + self.eps, dy + self.eps)
        intensity = self.softplus(intensity)
        direction = self.tanh(direction)
        intensity = self.intensity_correct(intensity)
        direction = self.direction_correct(direction)
        out = self.fuse(torch.cat([intensity, direction], dim=1))
        return out, intensity, direction