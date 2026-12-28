import torch
import torch.nn as nn
import torch.nn.functional as F


class StripKernel(nn.Module):
    """Directional strip convolution kernel."""

    def __init__(self, channels, num_orientations=5, kernel_size=(5, 11),
                 gamma=0.5, delta=2.0, lambda_str=0.1, training=True,
                 path_mode="linear"):
        super().__init__()
        kh, kw = kernel_size
        if kh <= 0 or kw <= 0:
            raise ValueError("kernel_size must be positive")
        if not 0.0 < gamma <= 1.0:
            raise ValueError("gamma must lie in (0, 1]")
        if delta < 0.0:
            raise ValueError("delta must be non-negative")
        if lambda_str < 0.0:
            raise ValueError("lambda_str must be non-negative")
        if path_mode not in ("linear", "cosine"):
            raise ValueError("unknown path_mode")
        self.channels = channels
        self.num_orientations = num_orientations
        self.kh, self.kw = kh, kw
        self.gamma = gamma
        self.delta = delta
        self.lambda_str = lambda_str
        self.training_mode = bool(training)
        self.path_mode = path_mode
        shape = (num_orientations, channels, 1, self.kh, self.kw)
        self.weight = nn.Parameter(torch.zeros(shape))
        self.register_buffer("init_weight", torch.zeros(shape))
        self.register_buffer("initialized", torch.tensor(0.0))
        self.weight.requires_grad_(self.training_mode)

    def set_mode(self, training):
        self.training_mode = bool(training)
        self.weight.requires_grad_(self.training_mode)

    def _prepare_psi(self, psi):
        psi = torch.as_tensor(psi, dtype=torch.float32,
                              device=self.weight.device)
        if psi.ndim != 1:
            raise ValueError("psi must be one-dimensional")
        if psi.numel() == 0:
            raise ValueError("psi must contain at least one orientation")
        return psi[: self.num_orientations]

    def skeleton(self, psi):
        psi = self._prepare_psi(psi)
        kh, kw = self.kh, self.kw
        x0 = (kw - 1) / 2.0
        y0 = (kh - 1) / 2.0
        xs = torch.arange(kw, dtype=torch.float32, device=psi.device)
        ys = torch.arange(kh, dtype=torch.float32, device=psi.device)
        if self.path_mode == "cosine":
            t = torch.linspace(-1.0, 1.0, kw, device=psi.device)
            path = 0.5 * (1.0 + torch.cos(torch.pi * t))
        elif self.path_mode == "linear":
            path = torch.linspace(-1.0, 1.0, kw, device=psi.device)
        else:
            raise ValueError("unknown path_mode")
        base = torch.tensor(self.gamma, dtype=torch.float32,
                            device=psi.device)
        kernels = []
        for i in range(psi.shape[0]):
            p = psi[i]
            d = torch.abs(torch.sin(p) * (xs.view(1, -1) - x0)
                          - torch.cos(p) * (ys.view(-1, 1) - y0))
            w = path.view(1, -1) * torch.pow(base, d)
            w = torch.where(d <= self.delta, w, torch.zeros_like(w))
            kernels.append(w)
        return torch.stack(kernels, dim=0)

    def initialize(self, psi):
        psi = self._prepare_psi(psi)
        with torch.no_grad():
            k = psi.shape[0]
            skel = self.skeleton(psi).view(k, 1, 1, self.kh, self.kw)
            self.init_weight[:k].copy_(skel)
            self.weight[:k].copy_(skel)
            if k >= self.num_orientations:
                self.initialized.fill_(1.0)

    def forward(self, x, psi):
        psi = self._prepare_psi(psi)
        if not bool(self.initialized):
            self.initialize(psi)
        outs = []
        for i in range(psi.shape[0]):
            outs.append(F.conv2d(x, self.weight[i],
                                 padding=(self.kh // 2, self.kw // 2),
                                 groups=self.channels))
        return outs

    def structure_loss(self, psi):
        psi = self._prepare_psi(psi)
        skel = self.skeleton(psi).view(psi.shape[0], 1, 1, self.kh, self.kw)
        return self.lambda_str * ((self.weight[: psi.shape[0]] - skel) ** 2).sum()
