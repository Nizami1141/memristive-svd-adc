# Iteration-aware ADC resolution for memristive SVD

This Python reconstruction tests when a noisy power iteration can use a lower ADC resolution. The main experiment estimates three right singular vectors by power iteration and deflation. It compares fixed and two-stage resolution caps on Iris, Camera, Wisconsin Breast Cancer, Digits and a synthetic matrix.

The simulator follows the [public MATLAB model by Ding et al.](https://github.com/Dchenc12/memristive_svd/tree/1594ed9f612f94b9bfec8c9fac8600c94b468878). The supplied results are new Python runs. The original Python code and random seeds were unavailable. Energy values describe ADC conversion costs in a model. No chip measurements were performed.

## Run

Tested with Python 3.12.10 and NumPy 2.5.5. The input arrays are included in `proposal.npz`. No data download is needed.

```sh
python -m pip install -r requirements.txt
python -m unittest test_proposal -v
python proposal.py --matrices Iris --trials 2 --jobs 2 --out demo
python compare.py demo
```

The two-trial run checks the setup. To reproduce the full comparison, run the following commands from the repository root.

```sh
python proposal.py --trials 100 --seed 2 --jobs 8 --out rerun
python compare.py rerun
```

## Results and interpretation

- [Iris validation](verified/iris_validation.csv) compares 100 trials of 12 iterations per component with [Figure 3a source data](https://github.com/Dchenc12/memristive_svd/blob/1594ed9f612f94b9bfec8c9fac8600c94b468878/source_data/Source_Data_Fig3.xlsx), cells B14, I14 and P14. The means are 24.8672, 5.9494 and 3.4544. The largest relative difference is 0.61% for the means and 1.22% for the medians.
- [Controller comparison](verified/comparison.csv) reports the median of the per-run mean of 1 − |cos θ| over three vectors. A failure exceeds ten times the median error of the 12-bit, 60-step reference for that matrix. The `pdf_*` columns record the earlier proposal's values for comparison.
- [Resolution sweep](verified/sweep.csv) uses the first 60 seeds. [Spectral ratios](verified/ratios.csv) and the [Digits convergence trace](verified/fig2.csv) help explain why closely spaced singular values make early stopping difficult.

Switching from 8 to 12 bits decreased median error in all five samples. On Digits the failure rate fell from 51% to 43%. The modeled energy effect depends on the converter. On Camera, 5 to 9 bits used about 17.5% of the fixed 12-bit cost in the exponential model and about 114.5% in the linear model.

## Implementation

`proposal.py` implements the noisy differential arrays, two weight slices, bit-serial products, repeated deflation vectors and stopping rules. `compare.py` calculates the summary tables. The original synthetic bases and image resizing settings were unspecified. This version uses seed 2026, singular-value ratio 0.85 and bilinear resizing to 128 × 128. It standardizes Wisconsin features and centers the columns of Camera and Digits.

The [preliminary experiment](preliminary/) uses a different single-vector comparison. Keep its results separate from the three-vector study. Data attribution and upstream licensing are in [NOTICE.txt](NOTICE.txt) and [LICENSE](LICENSE).
