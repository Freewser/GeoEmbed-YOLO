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


class Sobel3D(nn.Module):
    """3D cross-modal Sobel edge perception."""

    def __init__(self, channels, cpg=16, eps=1e-6, xy_mode="intensity"):
        super().__init__()
        if channels != int(channels) or channels < 1:
            raise ValueError(
                f"channels must be a positive integer, got {channels!r}"
            )
        if not eps > 0:
            raise ValueError(f"eps must be strictly positive, got {eps!r}")
        if xy_mode not in ("intensity", "volume"):
            raise ValueError(f"xy_mode must be 'intensity' or 'volume', got {xy_mode!r}")
        self.channels = int(channels)
        self.cpg = max(1, int(cpg))
        self.groups = _groups_for_cpg(self.channels, self.cpg)
        self.cpg_effective = self.channels // self.groups
        self.eps = eps
        self.xy_mode = xy_mode
        smooth = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]])
        gx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        gy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])
        self.register_buffer(
            "smooth_kernel", smooth.view(1, 1, 3, 3).repeat(self.channels, 1, 1, 1)
        )
        self.register_buffer(
            "gx_kernel", gx.view(1, 1, 3, 3).repeat(self.channels, 1, 1, 1)
        )
        self.register_buffer(
            "gy_kernel", gy.view(1, 1, 3, 3).repeat(self.channels, 1, 1, 1)
        )
        self.fuse = nn.Conv2d(3 * self.channels, self.channels, 1, groups=self.groups)

    def _smooth(self, v):
        return F.conv2d(v, self.smooth_kernel, padding=1, groups=self.channels)

    def _validate(self, name, t):
        if not torch.is_tensor(t):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
        if t.dim() != 4 or t.shape[1] != self.channels:
            raise ValueError(
                "Sobel3D expects a (B, C, H, W) tensor with "
                f"C = {self.channels} for {name}, got shape {tuple(t.shape)}"
            )
        if not torch.is_floating_point(t):
            raise TypeError(f"{name} must be a floating-point tensor, got {t.dtype}")

    def forward(self, fx, i2d, d2d):
        self._validate("fx", fx)
        self._validate("i2d", i2d)
        self._validate("d2d", d2d)
        if not (fx.shape == i2d.shape == d2d.shape):
            raise ValueError(
                "fx, i2d and d2d must share the same (B, C, H, W) shape, got "
                f"{tuple(fx.shape)}, {tuple(i2d.shape)}, {tuple(d2d.shape)}"
            )
        v = torch.stack([fx, i2d, d2d], dim=2)
        dz = self._smooth(v[:, :, 0]) - self._smooth(v[:, :, 2])
        if self.xy_mode == "intensity":
            dx = F.conv2d(v[:, :, 1], self.gx_kernel, padding=1, groups=self.channels)
            dy = F.conv2d(v[:, :, 1], self.gy_kernel, padding=1, groups=self.channels)
        else:
            vz = v[:, :, 0] + 2.0 * v[:, :, 1] + v[:, :, 2]
            dx = F.conv2d(vz, self.gx_kernel, padding=1, groups=self.channels)
            dy = F.conv2d(vz, self.gy_kernel, padding=1, groups=self.channels)
        norm = torch.sqrt(dx * dx + dy * dy + dz * dz + self.eps)
        dx = dx / norm
        dy = dy / norm
        dz = dz / norm
        out = self.fuse(torch.cat([dx, dy, dz], dim=1))
        return out, (dx, dy, dz)

    def extra_repr(self):
        return (
            f"channels={self.channels}, cpg={self.cpg}, groups={self.groups}, "
            f"eps={self.eps}, xy_mode={self.xy_mode!r}"
        )