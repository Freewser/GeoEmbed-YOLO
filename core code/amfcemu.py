import math

import torch
import torch.nn as nn


class AMFCEU(nn.Module):
    """Adaptive multi-dimensional feature contribution equilibrating unit."""

    def __init__(self, channels, tx=0.7, t2d=0.2, t3d=0.1, eps=1e-6):
        super().__init__()
        self.channels = int(channels)
        self.tx = float(tx)
        self.t2d = float(t2d)
        self.t3d = float(t3d)
        self.eps = float(eps)
        self.fuse = nn.Conv2d(self.channels, self.channels, 1)
        self.act = nn.LeakyReLU(0.1)

    def _mav(self, x):
        return x.abs().mean(dim=(1, 2, 3), keepdim=True)

    def _entropy(self, x):
        p = x.abs().mean(dim=(2, 3))
        p = p / (p.sum(dim=1, keepdim=True) + self.eps)
        return -(p * torch.log2(p + self.eps)).sum(dim=1)

    def _branch_entropies(self, fx, f2d, f3d):
        return (
            self._entropy(fx).mean(),
            self._entropy(f2d).mean(),
            self._entropy(f3d).mean(),
        )

    def target_contributions(self, fx, f2d, f3d):
        self.check_alignment(fx, f2d, f3d)
        hx, h2, h3 = self._branch_entropies(fx, f2d, f3d)
        s = hx + h2 + h3 + self.eps
        return hx / s, h2 / s, h3 / s

    def forward(self, fx, f2d, f3d, tx=None, t2d=None, t3d=None):
        self.check_alignment(fx, f2d, f3d)
        tx = self.tx if tx is None else tx
        t2d = self.t2d if t2d is None else t2d
        t3d = self.t3d if t3d is None else t3d
        wx = tx / (self._mav(fx) + self.eps)
        w2 = t2d / (self._mav(f2d) + self.eps)
        w3 = t3d / (self._mav(f3d) + self.eps)
        z = wx + w2 + w3
        wx, w2, w3 = wx / z, w2 / z, w3 / z
        fused = wx * fx + w2 * f2d + w3 * f3d
        return self.act(self.fuse(fused)), (wx, w2, w3)

    def check_alignment(self, fx, f2d, f3d):
        channels = [t.shape[1] for t in (fx, f2d, f3d)]
        if len(set(channels)) != 1:
            raise ValueError(f"branches must be channel-aligned, got {channels}")
        if channels[0] != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {channels[0]}")
        return channels[0]

    @torch.no_grad()
    def measure_entropy(self, fx, f2d, f3d):
        self.check_alignment(fx, f2d, f3d)
        hx, h2, h3 = (float(v) for v in self._branch_entropies(fx, f2d, f3d))
        s = hx + h2 + h3 + self.eps
        return {"Hx": hx, "H2D": h2, "H3D": h3, "ratio": (hx / s, h2 / s, h3 / s)}

    @staticmethod
    def sensitivity_sweeps():
        semantic_share = [
            (1.00, 0.00, 0.00),
            (0.80, 0.10, 0.10),
            (0.70, 0.15, 0.15),
            (0.60, 0.20, 0.20),
            (0.50, 0.25, 0.25),
            (0.40, 0.30, 0.30),
        ]
        split_2d3d = [
            (0.70, 0.30, 0.00),
            (0.70, 0.25, 0.05),
            (0.70, 0.20, 0.10),
            (0.70, 0.15, 0.15),
            (0.70, 0.10, 0.20),
            (0.70, 0.00, 0.30),
        ]
        return semantic_share, split_2d3d

    def set_target_contributions(self, tx, t2d, t3d):
        values = (float(tx), float(t2d), float(t3d))
        if not all(math.isfinite(v) for v in values):
            raise ValueError("target contributions must be finite")
        if any(v < 0.0 for v in values):
            raise ValueError("target contributions must be non-negative")
        s = sum(values)
        if s <= 0.0:
            raise ValueError("target contributions must sum to a positive value")
        self.tx, self.t2d, self.t3d = (v / s for v in values)