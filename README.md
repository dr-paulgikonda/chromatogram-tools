# chromatogram-tools

Peak detection, integration and USP ⟨621⟩ system suitability computed from the
raw detector trace.

Every suitability number here is derived from the signal itself rather than
read off a vendor report. That matters: a plate count quoted next to a tailing
factor of 1.8 is suspect, because the equation that produced it assumes a
symmetric peak. When both come from the same integrated peak, the
inconsistency is visible.

## Install

```
git clone https://github.com/dr-paulgikonda/chromatogram-tools
cd chromatogram-tools
pip install numpy scipy
```

## Use

```python
import numpy as np
import chromatogram as c

t, y = np.loadtxt("export.csv", delimiter=",", unpack=True)

noise = c.estimate_noise(y, segment=slice(0, 1500))   # a blank region
y = y - c.baseline_drift(y, window=601)

peaks = c.find_peaks(t, y, threshold=5 * noise)
for p in peaks:
    print(p.retention_time, p.area, p.tailing_factor, p.plates_half_height)

print(c.resolution(peaks[0], peaks[1]))
print(c.area_percent(peaks))
```

Run the worked example:

```
python examples/related_substances.py
```

It takes a simulated five-peak trace through noise estimation, baseline
correction, integration, system suitability and area normalisation — and
reports a **resolution failure at 1.92** against the 2.0 criterion, which is
the kind of result the run actually has to be judged on.

## What it computes

| Parameter | Equation | Where it comes from |
|---|---|---|
| Plate count | N = 5.54 (t_R / W₀.₅)² | USP ⟨621⟩, half-height form |
| Tailing factor | T = W₀.₀₅ / 2f | USP ⟨621⟩ |
| Asymmetry | A_s = b / a | EP, computed at 5% height |
| Resolution | Rs = 2 Δt / (W₁ + W₂) | USP, tangent widths from W₀.₅ |
| Resolution (EP) | Rs = 1.18 Δt / (W₀.₅,₁ + W₀.₅,₂) | EP half-height form |
| Retention factor | k′ = (t_R − t₀) / t₀ | |
| Selectivity | α = k′₂ / k′₁ | |
| Signal-to-noise | S/N = 2H / h | USP ⟨621⟩, peak-to-peak noise |
| Area % | normalised areas | related-substances reporting |

## Baseline

Two methods, for two situations:

- `baseline_asls` — asymmetric least squares (Eilers & Boelens). Penalises
  roughness and weights points below the current estimate downward, so peaks
  are pushed out of the baseline instead of averaged into it. Use it on a
  gradient trace with curvature.
- `baseline_drift` — rolling minimum, then smoothed. Linear in trace length,
  so it handles a long isocratic run where asLS would be too slow.

Noise is estimated as the peak-to-peak span over a blank region, which is the
USP definition, not as a standard deviation. The two differ by roughly a
factor of five, and using the wrong one moves every S/N result with it.

## Peak shape

`simulate` builds traces from exponentially modified Gaussians, which is the
shape a real column produces — a Gaussian with an exponential tail whose time
constant τ reflects the extra-column volume and the silanol activity. This
exists so the tests have peaks with known true parameters:

```python
y = c.simulate(t, [{"t_r": 4.1, "sigma": 0.05, "tau": 0.04, "height": 900}],
               noise=0.012, drift=1.5)
```

## Tests

```
python tests/test_chromatogram.py
```

Nine tests, each against a value derivable by hand:

- A Gaussian peak gives N = (t_R / σ)², matched to within 2%.
- A symmetric peak gives T = 1.00 and A_s = 1.00.
- Tailing factor increases monotonically with τ.
- FWHM equals 2.3548 σ.
- Two Gaussians 0.6 min apart with σ = 0.05 give Rs = 3.0.
- Peaks 0.04 min apart are correctly reported as one peak, not two.

## Deliberate limits

- Peaks are bounded where the signal returns to the integration threshold.
  Shoulders on a larger peak are reported as **one** peak rather than silently
  split. Deconvolution of a fused pair is a decision an analyst should make
  explicitly, not something a library should do quietly.
- No peak purity from diode-array spectra: that needs the spectral dimension,
  which a single trace does not carry.
- No vendor file formats. Export two columns and read them with `np.loadtxt`.

## Licence

MIT.
