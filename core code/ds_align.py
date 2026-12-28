import torch
import torch.nn as nn
import torch.nn.functional as F


class DSAlignment(nn.Module):
    """Feature-space alignment of the DS-Aggregator."""

    def __init__(self, channels, fl_channels=None, fz_channels=None, fy_channels=None):
        super().__init__()
        self.channels = int(channels)
        self.fl_channels = self.channels if fl_channels is None else int(fl_channels)
        self.fz_channels = self.channels if fz_channels is None else int(fz_channels)
        self.fy_channels = self.channels if fy_channels is None else int(fy_channels)
        self.proj = nn.Conv2d(
            self.fl_channels + self.fz_channels + self.fy_channels, self.channels, 1
        )
        self.reassign = nn.Conv2d(3 * self.channels, self.channels, 1)
        self.act = nn.LeakyReLU(0.1)

    def align(self, fl, fz, fy):
        self._check_scale_channels(fl, fz, fy)
        size = fz.shape[-2:]
        fl_aligned = F.interpolate(fl, size=size, mode="bilinear", align_corners=False)
        fy_aligned = F.interpolate(fy, size=size, mode="bilinear", align_corners=False)
        return self.proj(torch.cat([fl_aligned, fz, fy_aligned], dim=1))

    def merge(self, fd, fdtau, xin):
        if fd.shape[1] != self.channels or fdtau.shape[1] != self.channels:
            raise ValueError(
                "FD and F_DTAU must have {} channels, got {} and {}".format(
                    self.channels, fd.shape[1], fdtau.shape[1]
                )
            )
        if fd.shape[-2:] != xin.shape[-2:] or fdtau.shape[-2:] != xin.shape[-2:]:
            raise ValueError("FD and F_DTAU must share the spatial size of FZ")
        return self.act(self.reassign(torch.cat([fd, fdtau, xin], dim=1)))

    def forward(self, fl, fz, fy, fd, fdtau):
        xin = self.align(fl, fz, fy)
        return self.merge(fd, fdtau, xin)

    def _check_scale_channels(self, fl, fz, fy):
        for name, tensor, expected in (
            ("FL", fl, self.fl_channels),
            ("FZ", fz, self.fz_channels),
            ("FY", fy, self.fy_channels),
        ):
            if tensor.ndim != 4:
                raise ValueError("{} must be a 4-D (N, C, H, W) tensor".format(name))
            if tensor.shape[1] != expected:
                raise ValueError(
                    "{} has {} channels but {} were declared".format(
                        name, tensor.shape[1], expected
                    )
                )