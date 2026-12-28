import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BISA(nn.Module):
    """Boundary-Intelligent Self-Attention within shifted windows."""

    def __init__(self, dim, rank=8, window_size=7, shift=False, neg=-100.0):
        super().__init__()
        if not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"dim must be a positive integer, got {dim!r}")
        if not isinstance(window_size, int) or window_size <= 0:
            raise ValueError(f"window_size must be a positive integer, got {window_size!r}")
        if not isinstance(rank, int) or not 1 <= rank <= window_size * window_size:
            raise ValueError(
                f"rank must be an integer in [1, window_size ** 2], got {rank!r} for window_size={window_size}"
            )

        self.dim = dim
        self.rank = rank
        self.window_size = window_size
        self.shift = shift
        self.neg = float(neg)

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)

        self.E = nn.Linear(window_size * window_size, rank, bias=False)
        self.F = nn.Linear(window_size * window_size, rank, bias=False)

        self.edge_proj = nn.Conv2d(1, rank, 1, bias=False)

        bias_size = window_size if rank == 1 else 2 * window_size - 1
        self.bias_table = nn.Parameter(torch.zeros(bias_size, bias_size))

    def _partition(self, x, ws):
        b, c, h, w = x.shape
        if h % ws or w % ws:
            raise ValueError(f"spatial size {(h, w)} must be divisible by window size {ws}")
        x = x.view(b, c, h // ws, ws, w // ws, ws)
        x = x.permute(0, 2, 4, 3, 5, 1).contiguous()
        return x.view(-1, ws * ws, c)

    def _partition_map(self, x, ws):
        b, c, h, w = x.shape
        if h % ws or w % ws:
            raise ValueError(f"spatial size {(h, w)} must be divisible by window size {ws}")
        x = x.view(b, c, h // ws, ws, w // ws, ws)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        return x.view(-1, c, ws, ws)

    def _reverse(self, x, ws, b, c, h, w):
        if h % ws or w % ws:
            raise ValueError(f"spatial size {(h, w)} must be divisible by window size {ws}")
        x = x.view(b, h // ws, w // ws, ws, ws, c)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        return x.view(b, c, h, w)

    def _bias(self, ws, device, dtype):
        ys = torch.arange(ws, device=device).view(-1, 1).expand(ws, ws).reshape(-1)
        xs = torch.arange(ws, device=device).view(1, -1).expand(ws, ws).reshape(-1)

        if self.rank == 1:
            c0 = (ws - 1) / 2.0
            ky = torch.full((1,), c0, device=device)
            kx = torch.full((1,), c0, device=device)
        else:
            ky = torch.linspace(0, ws - 1, self.rank, device=device)
            kx = torch.linspace(0, ws - 1, self.rank, device=device)

        dy = torch.floor(ys.view(-1, 1) - ky.view(1, -1)).long()
        dx = torch.floor(xs.view(-1, 1) - kx.view(1, -1)).long()
        if self.rank == 1:
            dy = dy + ws // 2
            dx = dx + ws // 2
        else:
            dy = dy + ws - 1
            dx = dx + ws - 1
        return self.bias_table[dy, dx].to(dtype=dtype)

    def _prepare_edge(self, edge, x):
        if edge.dim() == 3:
            edge = edge.unsqueeze(1)
        if edge.dim() != 4:
            raise ValueError(f"edge must have 3 or 4 dimensions, got {edge.shape}")
        if edge.shape[0] != x.shape[0]:
            raise ValueError(f"edge batch {edge.shape[0]} does not match x batch {x.shape[0]}")
        if edge.shape[1] != 1:
            edge = edge.mean(dim=1, keepdim=True)
        if edge.shape[-2:] != x.shape[-2:]:
            edge = F.interpolate(edge, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return edge

    def forward(self, x, edge):
        if x.dim() != 4:
            raise ValueError(f"x must have shape (B, C, H, W), got {x.shape}")
        if x.shape[1] != self.dim:
            raise ValueError(f"x has {x.shape[1]} channels but this BISA expects dim={self.dim}")
        if x.shape[-2] <= 0 or x.shape[-1] <= 0:
            raise ValueError(f"x spatial dimensions must be positive, got {x.shape[-2:]}")

        edge = self._prepare_edge(edge, x)

        b, c, h0, w0 = x.shape
        ws = self.window_size

        ph = (ws - h0 % ws) % ws
        pw = (ws - w0 % ws) % ws
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph))
            edge = F.pad(edge, (0, pw, 0, ph))
        h, w = x.shape[-2:]

        shift = ws // 2 if self.shift else 0
        if shift:
            x = torch.roll(x, shifts=(-shift, -shift), dims=(-2, -1))
            edge = torch.roll(edge, shifts=(-shift, -shift), dims=(-2, -1))

        xw = self._partition(x, ws)
        ew = self._partition_map(edge, ws)

        q = self.q(xw)
        k = self.k(xw)
        v = self.v(xw)

        kp = self.E(k.transpose(1, 2))
        vp = self.F(v.transpose(1, 2))

        attn = torch.matmul(q, kp) / math.sqrt(self.dim)

        sal = self.edge_proj(ew).flatten(2).transpose(1, 2)

        mean = sal.mean(dim=1, keepdim=True)
        hard = torch.where(sal > mean, torch.zeros_like(sal), torch.full_like(sal, self.neg))
        mask = hard + sal - sal.detach()

        attn = attn + mask + self._bias(ws, x.device, attn.dtype)

        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, vp.transpose(1, 2))
        out = self.out(out)
        out = self._reverse(out, ws, b, c, h, w)

        if shift:
            out = torch.roll(out, shifts=(shift, shift), dims=(-2, -1))
        if ph or pw:
            out = out[..., :h0, :w0]
        return out
