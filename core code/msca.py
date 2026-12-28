import torch
import torch.nn as nn
import torch.nn.functional as F


class MSCA(nn.Module):
    """Multi-Scale Convolutional Attention."""

    def __init__(self, dim, scales=(3, 5, 7), reduction=16):
        super().__init__()
        if not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"dim must be a positive integer, got {dim!r}")
        if not isinstance(scales, (tuple, list)) or len(scales) == 0:
            raise ValueError(f"scales must be a non-empty tuple or list, got {scales!r}")
        for scale in scales:
            if not isinstance(scale, int) or scale <= 0:
                raise ValueError(f"scales must contain positive integers, got {scales!r}")
        if not isinstance(reduction, int) or reduction <= 0:
            raise ValueError(f"reduction must be a positive integer, got {reduction!r}")

        self.dim = dim
        self.scales = tuple(scales)
        self.reduction = reduction

        hidden = max(dim // reduction, 1)
        self.w1 = nn.Linear(len(self.scales) * dim, hidden)
        self.w2 = nn.Linear(hidden, dim)

    def channel_weights(self, x):
        self._check_input(x)
        feats = []
        for scale in self.scales:
            y = F.adaptive_avg_pool2d(x, scale)
            y = F.adaptive_avg_pool2d(y, 1)
            feats.append(y)
        z = torch.cat(feats, dim=1)
        z = z.flatten(1)
        z = F.relu(self.w1(z))
        z = torch.sigmoid(self.w2(z))
        return z.view(z.shape[0], self.dim, 1, 1)

    def _check_input(self, x):
        if x.dim() != 4:
            raise ValueError(f"x must have shape (B, C, H, W), got {x.shape}")
        if x.shape[1] != self.dim:
            raise ValueError(f"x has {x.shape[1]} channels but this MSCA expects dim={self.dim}")
        if x.shape[-2] <= 0 or x.shape[-1] <= 0:
            raise ValueError(f"x spatial dimensions must be positive, got {x.shape[-2:]}")

    def forward(self, x):
        self._check_input(x)
        return self.channel_weights(x) * x
