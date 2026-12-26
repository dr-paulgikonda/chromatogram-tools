"""Tested against peaks whose true parameters are known by construction."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import chromatogram as c


def gaussian_trace(t_r=3.0, sigma=0.05, height=100.0, n=8000):
    t = np.linspace(0.0, 12.0, n)
    return t, c.simulate(t, [{"t_r": t_r, "sigma": sigma, "height": height}])


def test_plate_count_matches_theory_for_a_gaussian():
    # For a Gaussian peak, N = (t_R / sigma)^2 exactly.
    t, y = gaussian_trace(t_r=3.0, sigma=0.05)
    peak = c.find_peaks(t, y, threshold=1.0)[0]
    expected = (3.0 / 0.05) ** 2
    assert abs(peak.plates_half_height - expected) / expected < 0.02


def test_symmetric_peak_has_tailing_factor_of_one():
    t, y = gaussian_trace()
    peak = c.find_peaks(t, y, threshold=1.0)[0]
    assert abs(peak.tailing_factor - 1.0) < 0.05
    assert abs(peak.asymmetry_factor - 1.0) < 0.05


def test_tailing_is_detected_and_grows_with_tau():
    t = np.linspace(0.0, 12.0, 8000)
    factors = []
    for tau in (0.0, 0.05, 0.12, 0.25):
        y = c.simulate(t, [{"t_r": 5.0, "sigma": 0.05, "tau": tau,
                            "height": 100.0}])
        factors.append(c.find_peaks(t, y, threshold=1.0)[0].tailing_factor)
    assert all(b > a for a, b in zip(factors, factors[1:])), factors
    assert factors[0] < 1.1 and factors[-1] > 1.5


def test_half_height_width_matches_theory():
    # FWHM of a Gaussian is 2*sqrt(2 ln 2)*sigma = 2.3548 sigma.
    t, y = gaussian_trace(sigma=0.08)
    peak = c.find_peaks(t, y, threshold=1.0)[0]
    assert abs(peak.width_50 - 2.3548 * 0.08) < 0.004


def test_resolution_of_two_baseline_separated_peaks():
    t = np.linspace(0.0, 12.0, 8000)
    y = c.simulate(t, [{"t_r": 4.0, "sigma": 0.05, "height": 100.0},
                       {"t_r": 4.6, "sigma": 0.05, "height": 100.0}])
    p1, p2 = c.find_peaks(t, y, threshold=1.0)[:2]
    # USP Rs = 2 dt / (W1 + W2) with tangent width W = 4 sigma,
    # so Rs = 2 * 0.6 / (0.2 + 0.2) = 3.0
    assert abs(c.resolution(p1, p2) - 3.0) < 0.2


def test_two_peaks_are_resolved_and_one_is_not():
    t = np.linspace(0.0, 12.0, 8000)
    far = c.simulate(t, [{"t_r": 4.0, "sigma": 0.05, "height": 100.0},
                         {"t_r": 5.0, "sigma": 0.05, "height": 100.0}])
    assert len(c.find_peaks(t, far, threshold=1.0)) == 2
    near = c.simulate(t, [{"t_r": 4.00, "sigma": 0.05, "height": 100.0},
                          {"t_r": 4.04, "sigma": 0.05, "height": 100.0}])
    assert len(c.find_peaks(t, near, threshold=1.0)) == 1


def test_area_percent_sums_to_one_hundred():
    t = np.linspace(0.0, 12.0, 6000)
    y = c.simulate(t, [{"t_r": 3.0, "sigma": 0.05, "height": 100.0},
                       {"t_r": 6.0, "sigma": 0.05, "height": 5.0},
                       {"t_r": 8.0, "sigma": 0.05, "height": 2.0}])
    pct = c.area_percent(c.find_peaks(t, y, threshold=0.5))
    assert abs(sum(pct) - 100.0) < 1e-6
    assert pct[0] > 90.0


def test_baseline_removes_a_linear_drift():
    t = np.linspace(0.0, 12.0, 6000)
    y = c.simulate(t, [{"t_r": 6.0, "sigma": 0.05, "height": 100.0}],
                   drift=40.0)
    corrected = y - c.baseline_drift(y, 301)
    ends = np.r_[corrected[:200], corrected[-200:]]
    assert abs(ends.mean()) < 1.0


def test_capacity_factor_and_selectivity():
    t = np.linspace(0.0, 12.0, 8000)
    y = c.simulate(t, [{"t_r": 4.0, "sigma": 0.05, "height": 100.0},
                       {"t_r": 7.0, "sigma": 0.05, "height": 100.0}])
    p1, p2 = c.find_peaks(t, y, threshold=1.0)[:2]
    assert abs(c.capacity_factor(p1, t0=1.0) - 3.0) < 0.02
    assert abs(c.selectivity(p1, p2, t0=1.0) - 2.0) < 0.02


if __name__ == "__main__":
    for fn in list(globals().values()):
        if callable(fn) and getattr(fn, "__name__", "").startswith("test_"):
            fn()
            print("pass:", fn.__name__)
