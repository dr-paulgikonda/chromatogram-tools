"""
chromatogram.py - peak detection, integration and the USP <621> system
suitability parameters, computed from a raw detector trace.

The point of this module is that every suitability number is derived from the
signal itself rather than read off a vendor report. If a plate count is wrong
because the peak is tailing, that shows up here, because the same peak is used
for both.

Paul Gikonda
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ----------------------------------------------------------------------------
# Baseline
# ----------------------------------------------------------------------------

def baseline_asls(y, lam: float = 1e5, p: float = 0.01,
                  n_iter: int = 20) -> np.ndarray:
    """Asymmetric least-squares baseline (Eilers & Boelens).

    Penalises roughness with `lam` and weights points below the current
    estimate by `p`, so peaks are pushed out of the baseline rather than
    averaged into it. The defaults suit a UV trace with a slow drift.
    """
    y = np.asarray(y, float)
    n = len(y)
    # Second-difference penalty matrix, built in banded form.
    D = np.diff(np.eye(n), 2, axis=0)
    DtD = lam * (D.T @ D)
    w = np.ones(n)
    z = y.copy()
    for _ in range(n_iter):
        W = np.diag(w)
        z = np.linalg.solve(W + DtD, w * y)
        w = p * (y > z) + (1 - p) * (y <= z)
    return z


def baseline_drift(y, window: int = 101) -> np.ndarray:
    """Cheap rolling-minimum baseline for long traces where asLS is too slow."""
    y = np.asarray(y, float)
    half = window // 2
    pad = np.pad(y, half, mode="edge")
    mins = np.array([pad[i:i + window].min() for i in range(len(y))])
    # Smooth the staircase the rolling minimum leaves behind.
    kernel = np.ones(window) / window
    return np.convolve(np.pad(mins, half, mode="edge"), kernel, "valid")[:len(y)]


def estimate_noise(y, segment: slice | None = None) -> float:
    """Peak-to-peak noise over a blank region, the USP <621> definition.

    If no region is given, the quietest 5% window of the trace is used.
    """
    y = np.asarray(y, float)
    if segment is not None:
        seg = y[segment]
        return float(seg.max() - seg.min())
    w = max(10, len(y) // 20)
    best = None
    for i in range(0, len(y) - w, max(1, w // 4)):
        seg = y[i:i + w]
        span = seg.max() - seg.min()
        if best is None or span < best:
            best = span
    return float(best)


# ----------------------------------------------------------------------------
# Peaks
# ----------------------------------------------------------------------------

@dataclass
class Peak:
    """One integrated peak and the parameters computed from its shape."""

    index: int
    retention_time: float
    height: float
    area: float
    start: int
    end: int
    width_50: float      # width at half height
    width_5: float       # width at 5% height, for tailing
    a_5: float           # leading half-width at 5%
    b_5: float           # trailing half-width at 5%

    @property
    def tailing_factor(self) -> float:
        """USP <621> T = W(0.05) / 2f, f being the leading half-width."""
        return self.width_5 / (2.0 * self.a_5) if self.a_5 > 0 else float("inf")

    @property
    def asymmetry_factor(self) -> float:
        """EP asymmetry A_s = b/a at 10% height, computed here at 5%."""
        return self.b_5 / self.a_5 if self.a_5 > 0 else float("inf")

    @property
    def plates_half_height(self) -> float:
        """N = 5.54 (t_R / W_0.5)^2, the USP tangent-free equation."""
        if self.width_50 <= 0:
            return 0.0
        return 5.54 * (self.retention_time / self.width_50) ** 2

    def __str__(self) -> str:
        return (f"peak {self.index} at {self.retention_time:.3f} min: "
                f"area {self.area:.0f}, height {self.height:.0f}, "
                f"T={self.tailing_factor:.2f}, N={self.plates_half_height:.0f}")


def find_peaks(t, y, threshold: float | None = None,
               min_width: int = 3) -> list[Peak]:
    """Detect peaks and integrate them between their baseline return points.

    `threshold` defaults to five times the estimated peak-to-peak noise, which
    is the usual integration cut-off for an assay. Peaks are bounded where the
    signal falls back to the threshold, so shoulders riding on a larger peak
    are reported as one peak rather than silently split.
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if threshold is None:
        threshold = 5.0 * estimate_noise(y)

    above = y > threshold
    peaks: list[Peak] = []
    i = 0
    n = len(y)
    idx = 0
    while i < n:
        if not above[i]:
            i += 1
            continue
        j = i
        while j < n and above[j]:
            j += 1
        if j - i >= min_width:
            seg = y[i:j]
            apex_local = int(np.argmax(seg))
            apex = i + apex_local
            height = float(y[apex])
            area = float(np.trapezoid(seg, t[i:j]))
            w50 = _width_at(t, y, apex, i, j, 0.50)
            a5, b5 = _half_widths_at(t, y, apex, i, j, 0.05)
            peaks.append(Peak(
                index=idx, retention_time=float(t[apex]), height=height,
                area=area, start=i, end=j, width_50=w50,
                width_5=a5 + b5, a_5=a5, b_5=b5))
            idx += 1
        i = j
    return peaks


def _crossing(t, y, apex: int, lo: int, hi: int, level: float,
              direction: int) -> float:
    """Interpolated time at which the trace crosses `level`, walking outward."""
    i = apex
    while lo <= i + direction < hi and y[i + direction] > level:
        i += direction
    j = i + direction
    if j < lo or j >= hi:
        return float(t[i])
    y1, y2 = y[i], y[j]
    if y1 == y2:
        return float(t[i])
    frac = (y1 - level) / (y1 - y2)
    return float(t[i] + frac * (t[j] - t[i]))


def _width_at(t, y, apex, lo, hi, fraction: float) -> float:
    level = y[apex] * fraction
    left = _crossing(t, y, apex, lo, hi, level, -1)
    right = _crossing(t, y, apex, lo, hi, level, +1)
    return float(right - left)


def _half_widths_at(t, y, apex, lo, hi, fraction: float) -> tuple[float, float]:
    level = y[apex] * fraction
    left = _crossing(t, y, apex, lo, hi, level, -1)
    right = _crossing(t, y, apex, lo, hi, level, +1)
    return float(t[apex] - left), float(right - t[apex])


# ----------------------------------------------------------------------------
# Pairwise parameters
# ----------------------------------------------------------------------------

def resolution(p1: Peak, p2: Peak) -> float:
    """USP Rs = 2(t2 - t1) / (W1 + W2), using tangent widths from W_0.5."""
    w1 = p1.width_50 / 0.5887          # convert half-height to tangent width
    w2 = p2.width_50 / 0.5887
    return 2.0 * abs(p2.retention_time - p1.retention_time) / (w1 + w2)


def resolution_half_height(p1: Peak, p2: Peak) -> float:
    """EP resolution: 1.18 (t2 - t1) / (W0.5,1 + W0.5,2)."""
    return 1.18 * abs(p2.retention_time - p1.retention_time) / (p1.width_50 + p2.width_50)


def capacity_factor(peak: Peak, t0: float) -> float:
    """Retention factor k' = (t_R - t_0) / t_0."""
    return (peak.retention_time - t0) / t0


def selectivity(p1: Peak, p2: Peak, t0: float) -> float:
    """alpha = k'_2 / k'_1."""
    k1 = capacity_factor(p1, t0)
    k2 = capacity_factor(p2, t0)
    return k2 / k1 if k1 else float("inf")


def area_percent(peaks: list[Peak]) -> list[float]:
    """Area normalisation, the basis of a related-substances result."""
    total = sum(p.area for p in peaks)
    return [100.0 * p.area / total for p in peaks] if total else []


# ----------------------------------------------------------------------------
# Simulation, for tests and for teaching
# ----------------------------------------------------------------------------

def emg(t, t_r: float, sigma: float, tau: float, height: float) -> np.ndarray:
    """Exponentially modified Gaussian: the shape a real column produces.

    tau is the exponential time constant that produces the tail. tau = 0 gives
    a symmetric Gaussian; larger tau gives the tailing seen with an active
    silanol surface or an overloaded column.
    """
    t = np.asarray(t, float)
    if tau <= 1e-12:
        return height * np.exp(-0.5 * ((t - t_r) / sigma) ** 2)
    z = (t - t_r) / sigma
    out = np.zeros_like(t)
    arg = 0.5 * (sigma / tau) ** 2 - z * sigma / tau
    # Evaluate in a numerically safe form: the exponential overflows for large
    # arguments, where the complementary error function underflows to match.
    from scipy.special import erfc
    safe = np.clip(arg, -700, 700)
    out = np.exp(safe) * erfc((sigma / tau - z) / np.sqrt(2.0))
    out *= height / max(out.max(), 1e-30)
    return out


def simulate(t, peaks: list[dict], noise: float = 0.0,
             drift: float = 0.0, seed: int = 0) -> np.ndarray:
    """Build a synthetic chromatogram from a list of peak specifications."""
    t = np.asarray(t, float)
    y = np.zeros_like(t)
    for spec in peaks:
        y += emg(t, spec["t_r"], spec.get("sigma", 0.05),
                 spec.get("tau", 0.0), spec["height"])
    if drift:
        y += drift * (t - t[0]) / (t[-1] - t[0])
    if noise:
        rng = np.random.default_rng(seed)
        y += rng.normal(0.0, noise, len(t))
    return y
