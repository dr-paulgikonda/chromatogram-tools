"""
A related-substances run, worked from the raw trace: baseline, integration,
system suitability, and the area-normalised impurity result.

The trace is simulated so that the true impurity levels are known. Replace
`t, y` with a two-column export from your data system and the rest is unchanged.

    python examples/related_substances.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import chromatogram as c

T0 = 1.20          # column void time, minutes
DISREGARD = 0.05   # % area below which peaks are not reported


def main() -> None:
    t = np.linspace(0.0, 15.0, 15000)
    raw = c.simulate(t, [
        {"t_r": 2.80, "sigma": 0.045, "tau": 0.03, "height": 1.8},    # imp A
        {"t_r": 4.10, "sigma": 0.050, "tau": 0.04, "height": 900.0},  # API
        {"t_r": 4.55, "sigma": 0.050, "tau": 0.05, "height": 3.2},    # imp B
        {"t_r": 7.30, "sigma": 0.060, "tau": 0.08, "height": 1.1},    # imp C
        {"t_r": 9.80, "sigma": 0.070, "tau": 0.12, "height": 0.4},    # imp D
    ], noise=0.012, drift=1.5, seed=11)

    noise = c.estimate_noise(raw, segment=slice(0, 1500))
    y = raw - c.baseline_drift(raw, window=601)

    print(f"peak-to-peak noise over the blank region: {noise:.4f} mAU")
    print(f"integration threshold (5x noise): {5 * noise:.4f} mAU\n")

    peaks = c.find_peaks(t, y, threshold=5 * noise)
    pct = c.area_percent(peaks)
    main_idx = int(np.argmax([p.area for p in peaks]))
    api = peaks[main_idx]

    print("System suitability on the principal peak")
    print(f"  retention time   {api.retention_time:7.3f} min")
    print(f"  retention factor {c.capacity_factor(api, T0):7.2f}"
          f"        (want 2-10)")
    print(f"  plates           {api.plates_half_height:7.0f}"
          f"        (want >= 2000)")
    print(f"  tailing factor   {api.tailing_factor:7.2f}"
          f"        (want <= 2.0)")

    nearest = peaks[main_idx + 1] if main_idx + 1 < len(peaks) else None
    if nearest is not None:
        rs = c.resolution(api, nearest)
        print(f"  resolution from the next peak {rs:6.2f}  (want >= 2.0)"
              f"   {'PASS' if rs >= 2.0 else 'FAIL'}")

    print("\nRelated substances, area normalisation")
    print(f"  {'RRT':>6} {'t_R':>7} {'area':>12} {'% area':>8} {'S/N':>7}  report")
    total_imp = 0.0
    for p, pc in zip(peaks, pct):
        rrt = p.retention_time / api.retention_time
        sn = c.signal_to_noise(p.height, noise) if hasattr(c, "signal_to_noise") \
            else 2.0 * p.height / noise
        if p is api:
            label = "principal peak"
        elif pc < DISREGARD:
            label = "below disregard limit"
        else:
            label = "report"
            total_imp += pc
        print(f"  {rrt:6.3f} {p.retention_time:7.3f} {p.area:12.1f} "
              f"{pc:8.3f} {sn:7.0f}  {label}")

    print(f"\n  total impurities (above {DISREGARD}% disregard limit): "
          f"{total_imp:.3f}%")
    print(f"  assay peak purity by area: {pct[main_idx]:.3f}%")
    print("\nAny peak with S/N below 10 sits under the quantitation limit and "
          "must not be reported as a number.")


if __name__ == "__main__":
    main()
