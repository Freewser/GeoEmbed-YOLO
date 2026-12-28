"""Batch Adaptive Directional Clustering."""

import cv2
import numpy as np


def _opening(img, k=3):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    return cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)


def _canny(img, low=50, high=150):
    return cv2.Canny(img, low, high)


def _hough(img, threshold=30, min_len=20, max_gap=5):
    lines = cv2.HoughLinesP(img, 1, np.pi / 180, threshold,
                            minLineLength=min_len, maxLineGap=max_gap)
    angles = []
    if lines is not None:
        for line in lines[:, 0]:
            x1, y1, x2, y2 = line
            angles.append(float(np.arctan2(y2 - y1, x2 - x1) % np.pi))
    return np.asarray(angles, dtype=np.float64)


def _circular_distance(a, b):
    d = np.abs(a - b)
    return np.minimum(d, np.pi - d)


def _circular_mean(vals):
    s = np.mean(np.sin(2.0 * vals))
    c = np.mean(np.cos(2.0 * vals))
    return float(0.5 * np.arctan2(s, c)) % np.pi


def _kmeans_circular(angles, k=5, iters=50, init="quantile"):
    """Circular K-Means on [0, pi); returns (centres, labels)."""
    angles = np.asarray(angles, dtype=np.float64)
    if len(angles) == 0:
        centers = np.linspace(0.0, np.pi, k, endpoint=False)
        return centers, np.zeros(0, dtype=int)

    def _initialise(mode):
        if mode == "quantile":
            qs = (np.arange(k) + 0.5) / k
            return np.quantile(angles, qs) % np.pi
        return np.linspace(0.0, np.pi, k, endpoint=False)

    def _lloyd(centers):
        labels = np.zeros(len(angles), dtype=int)
        for _ in range(iters):
            d = _circular_distance(angles[:, None], centers[None, :])
            labels = np.argmin(d, axis=1)
            new_centers = centers.copy()
            for j in range(k):
                vals = angles[labels == j]
                if len(vals) > 0:
                    new_centers[j] = _circular_mean(vals)
            if np.allclose(new_centers, centers, atol=1e-9):
                centers = new_centers
                break
            centers = new_centers
        d = _circular_distance(angles[:, None], centers[None, :])
        obj = float((d[np.arange(len(angles)), labels] ** 2).sum())
        return centers, labels, obj

    modes = [init]
    if init == "quantile":
        modes.append("uniform")
    best = None
    for mode in modes:
        centers, labels, obj = _lloyd(_initialise(mode))
        if best is None or obj < best[2]:
            best = (centers, labels, obj)
    centers, labels = best[0], best[1]

    order = np.argsort(centers)
    centers = centers[order]
    remap = np.empty_like(order)
    remap[order] = np.arange(k)
    labels = remap[labels]
    return centers, labels


def _silhouette(angles, labels, centers):
    """Mean silhouette coefficient of a circular clustering."""
    angles = np.asarray(angles, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    n = len(angles)
    if n < 2:
        return 0.0
    unique = np.unique(labels)
    if len(unique) < 2:
        return 0.0

    d = _circular_distance(angles[:, None], angles[None, :])
    sil = np.zeros(n, dtype=np.float64)
    for i in range(n):
        own = labels == labels[i]
        if own.sum() > 1:
            a = d[i, own].sum() / (own.sum() - 1)
        else:
            a = 0.0
        b = np.inf
        for j in unique:
            if j == labels[i]:
                continue
            other = labels == j
            if other.sum() > 0:
                b = min(b, d[i, other].mean())
        denom = max(a, b)
        sil[i] = 0.0 if denom == 0 else (b - a) / denom
    return float(sil.mean())


def _angular_coverage(angles, centers):
    """Fraction of angles within pi/(2K) of the nearest centre."""
    angles = np.asarray(angles, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    if len(angles) == 0 or len(centers) == 0:
        return 0.0
    k = len(centers)
    threshold = np.pi / (2.0 * k)
    d = _circular_distance(angles[:, None], centers[None, :])
    nearest = d.min(axis=1)
    return float((nearest < threshold).mean())


def select_k(angles, k_min=3, k_max=8, iters=50, max_points=4000):
    """Pick K in [k_min, k_max] by silhouette; returns (k, centres, score, coverage, scores)."""
    angles = np.asarray(angles, dtype=np.float64)
    if max_points is not None and len(angles) > max_points:
        idx = np.linspace(0, len(angles) - 1, max_points).round().astype(int)
        angles = angles[idx]
    if len(angles) < 2:
        centers = np.linspace(0.0, np.pi, k_min, endpoint=False)
        return k_min, centers, 0.0, 0.0, {}

    scores = {}
    best_k = k_min
    best_centers = None
    best_score = -np.inf
    for k in range(k_min, k_max + 1):
        centers, labels = _kmeans_circular(angles, k, iters=iters)
        score = _silhouette(angles, labels, centers)
        scores[k] = score
        if score > best_score:
            best_score = score
            best_k = k
            best_centers = centers

    coverage = _angular_coverage(angles, best_centers)
    return best_k, best_centers, best_score, coverage, scores


class BADC:
    """Batch Adaptive Directional Clustering."""

    def __init__(self, k=5, eta=0.1, offline=None, training=True,
                 auto_k=False, k_min=3, k_max=8):
        self.k = int(k)
        self.auto_k = bool(auto_k)
        self.k_min = int(k_min)
        self.k_max = int(k_max)
        if self.k < 1:
            raise ValueError("k must be a positive integer")
        if self.k_min < 2:
            raise ValueError("k_min must be >= 2 for silhouette analysis")
        if self.k_max < self.k_min:
            raise ValueError("k_max must be >= k_min")
        self.eta = float(eta)
        if offline is None:
            offline_arr = np.linspace(0.0, np.pi, self.k, endpoint=False)
        else:
            offline_arr = np.asarray(offline, dtype=np.float64).reshape(-1)
        if offline_arr.size != self.k:
            raise ValueError(
                "offline must contain exactly k={} angles, got {}".format(
                    self.k, offline_arr.size))
        self.offline = offline_arr
        self.centres = self.offline.copy()
        self.last_valid = None
        self.training = bool(training)
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self.last_k = self.k
        self.last_best_k = self.k
        self.last_silhouette = None
        self.last_coverage = None
        self.last_scores = None

    def reset(self):
        self.centres = self.offline.copy()
        self.last_valid = None
        self.last_k = self.k
        self.last_best_k = self.k
        self.last_silhouette = None
        self.last_coverage = None
        self.last_scores = None

    def set_mode(self, training):
        self.training = bool(training)

    def _angles_for_image(self, img):
        img = np.asarray(img)
        if img.ndim == 2:
            gray = img
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = self.clahe.apply(gray)
        gray = _opening(gray)
        edges = _canny(gray)
        return _hough(edges)

    def _centres_for_sample(self, angles):
        if len(angles) >= self.k:
            centers, _ = _kmeans_circular(angles, self.k)
            return centers

        if self.last_valid is not None:
            centres = self.last_valid.copy()
        else:
            centres = self.offline.copy()

        if len(angles) > 0:
            partial, _ = _kmeans_circular(angles, len(angles))
            n = min(len(partial), self.k)
            centres[:n] = partial[:n]
        return centres

    def __call__(self, images, valid=None):
        images = list(images)
        if valid is None:
            valid_mask = np.ones(len(images), dtype=bool)
        else:
            valid_mask = np.asarray(valid, dtype=bool).reshape(-1)
            if valid_mask.size != len(images):
                raise ValueError(
                    "valid must have one entry per image ({} != {})".format(
                        valid_mask.size, len(images)))

        centres_list = []
        all_angles = []
        for img, is_valid in zip(images, valid_mask):
            if is_valid:
                angles = self._angles_for_image(img)
            else:
                angles = np.zeros(0, dtype=np.float64)
            all_angles.append(angles)
            centres = self._centres_for_sample(angles)
            centres_list.append(np.sort(centres))

        batch_angles = (np.concatenate(all_angles)
                        if len(all_angles) > 0 else np.asarray([], dtype=np.float64))
        if len(batch_angles) >= self.k:
            if self.auto_k:
                best_k, _, best_score, coverage, scores = select_k(
                    batch_angles, self.k_min, self.k_max)
                centers, _ = _kmeans_circular(batch_angles, self.k)
                self.centres = np.sort(centers)
                self.last_k = self.k
                self.last_best_k = best_k
                self.last_silhouette = best_score
                self.last_coverage = coverage
                self.last_scores = scores
            else:
                centers, _ = _kmeans_circular(batch_angles, self.k)
                self.centres = np.sort(centers)
                self.last_k = self.k
            self.last_valid = self.centres.copy()
        elif len(batch_angles) > 0:
            partial, _ = _kmeans_circular(batch_angles, max(1, len(batch_angles)))
            centres = (self.last_valid.copy() if self.last_valid is not None
                       else self.offline.copy())
            n = min(len(partial), self.k)
            centres[:n] = partial[:n]
            self.centres = np.sort(centres)
            self.last_valid = self.centres.copy()

        return centres_list