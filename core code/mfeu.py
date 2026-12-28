import torch
import torch.nn as nn


class MFEU(nn.Module):
    """Multi-receptive-field dilated unit."""

    def __init__(self, channels, dilations=(1, 2, 3)):
        super().__init__()
        if int(channels) != channels:
            raise ValueError(f"channels must be an integer, got {channels!r}")
        channels = int(channels)
        if channels <= 0:
            raise ValueError(f"channels must be a positive integer, got {channels!r}")
        rates = []
        for d in dilations:
            if int(d) != d:
                raise ValueError(f"dilation rates must be integers, got {d!r}")
            rate = int(d)
            if rate <= 0:
                raise ValueError(f"dilation rates must be positive, got {d!r}")
            rates.append(rate)
        if not rates:
            raise ValueError("dilations must be a non-empty sequence")
        self.channels = channels
        self.dilations = tuple(rates)
        self.convs = nn.ModuleList([
            nn.Conv2d(channels, channels, 3, padding=d, dilation=d)
            for d in self.dilations
        ])
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x):
        if not torch.is_tensor(x):
            raise TypeError(f"expected a torch.Tensor, got {type(x).__name__}")
        if x.ndim != 4:
            raise ValueError(f"expected a 4-D (N, C, H, W) tensor, got {tuple(x.shape)}")
        if x.shape[1] != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {x.shape[1]}")
        out = None
        for conv in self.convs:
            y = conv(x)
            out = y if out is None else out + y
        return self.act(out)

    def extra_repr(self):
        return f"channels={self.channels}, dilations={self.dilations}"