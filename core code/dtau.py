import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def _floor_ste(x):
    """Floor with a straight-through estimator."""
    return x + (torch.floor(x) - x).detach()


class DTAU(nn.Module):
    """Dynamic-structured and scale-aware aggregator."""

    def __init__(self, channels, branches=5, base_ratio=0.65, tau=0.5,
                 power=2.0, beta=2.0, cmin=1, eps=1e-6, eta=0.1,
                 offline=None, training=True):
        super().__init__()
        self.channels = channels
        self.branches = branches
        self.tau = tau
        self.power = power
        self.beta = beta
        self.cmin = cmin
        self.eps = eps
        self.eta = float(eta)
        self.base_channels = int(round(channels * base_ratio))
        self.boost_channels = channels - self.base_channels
        self.channel_agg = nn.Conv2d(channels + 2, channels, 1)
        self.spatial_agg = nn.Conv2d(channels + 2, channels, 1)
        self.to_weight = nn.Linear(2 * channels, 1)
        self.offline = (
            torch.linspace(0.0, float(np.pi), branches + 1)[:-1].contiguous()
            if offline is None
            else torch.as_tensor(offline, dtype=torch.float32))
        self.register_buffer("prev", torch.zeros(branches))
        self.register_buffer("last_valid", torch.zeros(branches))
        self.register_buffer("has_history", torch.tensor(0.0))
        self.training_mode = bool(training)

    def reset(self):
        self.prev.zero_()
        self.last_valid.zero_()
        self.has_history.zero_()

    def set_mode(self, training):
        self.training_mode = bool(training)

    def _fill_angles(self, psi):
        k = psi.shape[0]
        if k >= self.branches:
            return psi[: self.branches]
        if bool(self.has_history):
            out = self.last_valid.to(device=psi.device, dtype=psi.dtype).clone()
        else:
            out = torch.as_tensor(self.offline, device=psi.device,
                                  dtype=psi.dtype).clone()
        out = out[: self.branches]
        if k > 0:
            out[:k] = psi[:k]
        return out

    def _weights(self, x, psi):
        b, c, h, w = x.shape
        k = psi.shape[0]
        enc = torch.stack([torch.sin(2.0 * psi), torch.cos(2.0 * psi)], dim=-1)
        enc = enc.view(1, k, 2, 1, 1).expand(b, k, 2, h, w)
        xrep = x.unsqueeze(1).expand(b, k, c, h, w)
        xa = torch.cat([xrep, enc], dim=2).reshape(b * k, c + 2, h, w)

        ch = F.adaptive_avg_pool2d(self.channel_agg(xa), 1)
        sp = F.adaptive_avg_pool2d(self.spatial_agg(xa), 1)
        feat = torch.cat([ch.flatten(2), sp.flatten(2)], dim=1).view(b, k, 2 * c)
        logits = self.to_weight(feat).squeeze(-1)
        return F.softmax(logits, dim=-1)

    def _project(self, raw, budget, cmin):
        raw = raw.clamp(min=float(cmin))
        q = _floor_ste(raw)
        total = int(q.sum().item())
        frac = raw - torch.floor(raw)
        if total < budget:
            order = torch.argsort(frac, descending=True)
            for i in range(budget - total):
                q[order[i]] += 1
        elif total > budget:
            excess = total - budget
            while excess > 0:
                if not bool((q > cmin).any()):
                    break
                idx = int(torch.argmax(q).item())
                q[idx] -= 1
                excess -= 1
        return q

    def _reserve_min(self, counts, cmin):
        counts = counts.clone()
        low = counts < cmin
        need = int((cmin - counts[low]).sum().item())
        counts[low] = cmin
        while need > 0:
            if not bool((counts > cmin).any()):
                break
            idx = int(torch.argmax(counts).item())
            counts[idx] -= 1
            need -= 1
        return counts

    def allocate(self, a, a_mean, prev):
        base = F.softmax(a_mean / self.tau, dim=0) ** self.power
        base = base / base.sum()
        cbase = self._project(base * self.base_channels, self.base_channels, 0)

        delta = F.relu(a - prev)
        p = torch.exp(self.beta * delta)
        p = p / (p.sum() + self.eps)
        cboost = self._project(p * self.boost_channels, self.boost_channels, 0)

        total = self._reserve_min(cbase + cboost, self.cmin)
        return total, cbase, cboost

    def route(self, feats, counts):
        K, C, H, W = feats.shape
        idx = torch.arange(C, device=feats.device).float()
        parts = []
        for i in range(K):
            count = counts[i]
            n = int(count.item())
            if n <= 0:
                continue
            count_f = count.float()
            hard = (idx < count_f).float()
            soft = count_f - idx
            weight = hard * (1.0 + soft - soft.detach())
            parts.append(feats[i, :n] * weight[:n].view(-1, 1, 1))
        if not parts:
            return feats.new_zeros((0, H, W))
        return torch.cat(parts, dim=0)

    def forward(self, x, psi, branch_feats=None, prev=None):
        psi = torch.as_tensor(psi, dtype=torch.float32, device=x.device)
        psi = self._fill_angles(psi)
        a = self._weights(x, psi)

        p = self.prev if prev is None else prev
        p = p.to(device=a.device, dtype=a.dtype)
        a_mean = a.mean(dim=0)

        counts_list = []
        cbase_list = []
        cboost_list = []
        for i in range(a.shape[0]):
            counts, cbase, cboost = self.allocate(a[i], a_mean, p)
            counts_list.append(counts)
            cbase_list.append(cbase)
            cboost_list.append(cboost)

        with torch.no_grad():
            a_batch = a.mean(dim=0)
            self.prev.mul_(1.0 - self.eta).add_(self.eta * a_batch)
            self.last_valid.copy_(psi)
            self.has_history.fill_(1.0)

        if branch_feats is not None:
            outs = []
            for i in range(a.shape[0]):
                outs.append(self.route(branch_feats[i], counts_list[i]))
            out = torch.stack(outs, dim=0)
            return out, counts_list, (cbase_list, cboost_list)

        scales = []
        for i in range(a.shape[0]):
            scale_i = torch.repeat_interleave(a[i], counts_list[i].long())
            scales.append(scale_i[: self.channels])
        scale = torch.stack(scales, dim=0)
        out = x * scale.view(x.shape[0], -1, 1, 1)
        return out, counts_list, (cbase_list, cboost_list)
