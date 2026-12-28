import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _corners(box):
    x1 = box[..., 0] - box[..., 2] / 2
    y1 = box[..., 1] - box[..., 3] / 2
    x2 = box[..., 0] + box[..., 2] / 2
    y2 = box[..., 1] + box[..., 3] / 2
    return x1, y1, x2, y2


def _intersection(p, g):
    px1, py1, px2, py2 = _corners(p)
    gx1, gy1, gx2, gy2 = _corners(g)
    ix1 = torch.maximum(px1, gx1)
    iy1 = torch.maximum(py1, gy1)
    ix2 = torch.minimum(px2, gx2)
    iy2 = torch.minimum(py2, gy2)
    iw = torch.clamp(ix2 - ix1, min=0)
    ih = torch.clamp(iy2 - iy1, min=0)
    return iw * ih


def _iou(p, g, eps=1e-6):
    inter = _intersection(p, g)
    area_p = p[..., 2] * p[..., 3]
    area_g = g[..., 2] * g[..., 3]
    union = area_p + area_g - inter
    return inter / torch.clamp(union, min=eps)


def _enclosing_diagonal_sq(p, g):
    px1, py1, px2, py2 = _corners(p)
    gx1, gy1, gx2, gy2 = _corners(g)
    x1 = torch.minimum(px1, gx1)
    y1 = torch.minimum(py1, gy1)
    x2 = torch.maximum(px2, gx2)
    y2 = torch.maximum(py2, gy2)
    return (x2 - x1) ** 2 + (y2 - y1) ** 2


def _check_boxes(box, name):
    if not torch.is_tensor(box):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(box)!r}")
    if not box.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor")
    if box.dim() < 1 or box.shape[-1] != 4:
        raise ValueError(
            f"{name} must have shape (..., 4) in (cx, cy, w, h) format, "
            f"got {tuple(box.shape)}"
        )
    with torch.no_grad():
        if not torch.isfinite(box).all():
            raise ValueError(f"{name} contains NaN or infinite values")
        if (box[..., 2] < 0).any() or (box[..., 3] < 0).any():
            raise ValueError(f"{name} contains a negative width or height")
    return box


class TDCB(nn.Module):
    """Target-aware dynamic component balancing loss."""

    def __init__(self, lambda_bg=0.5, eps=1e-6):
        super().__init__()
        if lambda_bg < 0:
            raise ValueError("lambda_bg must be non-negative")
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.lambda_bg = lambda_bg
        self.eps = eps

    def _background(self, p, g):
        inter = _intersection(p, g)
        area_p = p[..., 2] * p[..., 3]
        return (area_p - inter) / (area_p + self.eps)

    @staticmethod
    def _prepare_a95(a95, ref):
        a95 = torch.as_tensor(a95, dtype=ref.dtype, device=ref.device)
        if a95.numel() != 1:
            raise ValueError(f"a95 must be a scalar, got shape {tuple(a95.shape)}")
        return a95.reshape(()).detach()

    @staticmethod
    def compute_a95(boxes):
        """95th percentile of ground-truth box areas, linearly interpolated."""
        if not torch.is_tensor(boxes):
            boxes = torch.as_tensor(boxes)
        if boxes.dim() < 1 or boxes.shape[-1] != 4:
            raise ValueError(
                "boxes must have shape (..., 4) in (cx, cy, w, h) format, "
                f"got {tuple(boxes.shape)}"
            )
        with torch.no_grad():
            areas = (boxes[..., 2] * boxes[..., 3]).reshape(-1).float()
            if areas.numel() == 0:
                raise ValueError("cannot compute A_95 from an empty training set")
            if not torch.isfinite(areas).all():
                raise ValueError("box areas contain NaN or infinite values")
            if (areas < 0).any():
                raise ValueError("box areas must be non-negative")
            n = areas.numel()
            pos = 0.95 * (n - 1)
            lo = int(math.floor(pos))
            hi = int(math.ceil(pos))
            if lo == hi:
                return torch.kthvalue(areas, lo + 1).values
            vlo = torch.kthvalue(areas, lo + 1).values
            vhi = torch.kthvalue(areas, hi + 1).values
            return vlo * (1.0 - (pos - lo)) + vhi * (pos - lo)

    def forward(self, pred, gt, a95):
        pred = _check_boxes(pred, "pred")
        gt = _check_boxes(gt, "gt")
        if pred.shape != gt.shape:
            raise ValueError(
                f"pred and gt must have the same shape, got "
                f"{tuple(pred.shape)} and {tuple(gt.shape)}"
            )
        if pred.numel() == 0:
            raise ValueError("pred and gt must contain at least one box")
        a95 = self._prepare_a95(a95, pred)

        iou = _iou(pred, gt, self.eps)
        ls = 1.0 - iou

        rho2 = (pred[..., 0] - gt[..., 0]) ** 2 + (pred[..., 1] - gt[..., 1]) ** 2
        c2 = _enclosing_diagonal_sq(pred, gt)
        ll = rho2 / torch.clamp(c2, min=self.eps)

        pw, ph = pred[..., 2], pred[..., 3]
        gw, gh = gt[..., 2], gt[..., 3]
        delta_atan = (
            torch.atan(gw / torch.clamp(gh, min=self.eps))
            - torch.atan(pw / torch.clamp(ph, min=self.eps))
        )
        lv = (4.0 / math.pi ** 2) * delta_atan ** 2

        ap = pw * ph
        bs = (a95 / (ap + self.eps)).detach()
        bl = (ap / (a95 + self.eps)).detach()
        bv = (torch.abs(delta_atan) / (math.pi / 2)).detach()

        lbg = self._background(pred, gt)

        ltdcb = bs * ls + bl * ll + bv * lv + self.lambda_bg * lbg
        loss = ltdcb.mean()
        parts = {
            "ls": ls,
            "ll": ll,
            "lv": lv,
            "lbg": lbg,
            "bs": bs,
            "bl": bl,
            "bv": bv,
            "l_tdcb": ltdcb,
            "loss": loss,
        }
        return loss, parts


def distribution_focal_loss(pred_dist, target_ltrb, reg_max=16):
    """Distribution focal loss of the YOLO head."""
    target = target_ltrb.clamp(0.0, float(reg_max))
    left = torch.floor(target).long()
    right = (left + 1).clamp(max=reg_max)
    wl = right.float() - target
    wr = target - left.float()

    logp = F.log_softmax(pred_dist, dim=-1)
    logp_l = torch.gather(logp, -1, left.unsqueeze(-1)).squeeze(-1)
    logp_r = torch.gather(logp, -1, right.unsqueeze(-1)).squeeze(-1)
    loss = -(wl * logp_l + wr * logp_r)
    return loss.mean()


class DetectionObjective(nn.Module):
    """Complete objective: L_TDCB + L_cls + L_dfl + lambda_str * L_str."""

    def __init__(self, lambda_bg=0.5, lambda_str=0.1, lambda_cls=1.0,
                 lambda_dfl=1.0, eps=1e-6, reg_max=16):
        super().__init__()
        if lambda_str < 0 or lambda_cls < 0 or lambda_dfl < 0:
            raise ValueError("loss coefficients must be non-negative")
        if reg_max < 1:
            raise ValueError("reg_max must be a positive integer")
        self.tdcb = TDCB(lambda_bg=lambda_bg, eps=eps)
        self.lambda_str = lambda_str
        self.lambda_cls = lambda_cls
        self.lambda_dfl = lambda_dfl
        self.reg_max = reg_max

    def forward(self, pred_box, gt_box, a95, cls_logits, cls_target,
                dfl_logits, dfl_target, strip_weight=None, strip_skeleton=None):
        reg, parts = self.tdcb(pred_box, gt_box, a95)
        cls = F.binary_cross_entropy_with_logits(cls_logits, cls_target)
        dfl = distribution_focal_loss(dfl_logits, dfl_target, self.reg_max)
        total = reg + self.lambda_cls * cls + self.lambda_dfl * dfl
        structural = None
        if strip_weight is not None and strip_skeleton is not None:
            structural = ((strip_weight - strip_skeleton) ** 2).sum()
            total = total + self.lambda_str * structural
        parts.update({
            "cls": cls,
            "dfl": dfl,
            "l_str": structural,
            "total": total,
        })
        return total, parts