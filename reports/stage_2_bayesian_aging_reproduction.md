# Stage 2: Bayesian Aging Reproduction

Date: 2026-06-12 CST

## Implemented Paths

- Restored TensorFlow Probability compatibility by using `tf_keras` consistently in the variational aging model.
- Fixed the custom `MeanStdVar.build()` implementation.
- Added chronological 80/20 train/test evaluation for measured capacity.
- Registered the hybrid physics RNN's per-sequence `qMax` and `R0` as Keras weights.
- Extracted `qMax` and `R0` from all 343 real reference-discharge sequences.
- Added chronological Bayesian aging evaluations for extracted `qMax` and `R0`.

## Physics-Parameter Extraction

- Real reference-discharge sequences: 343
- Valid voltage points: 189,378
- Epochs: 10
- Masked voltage MSE: 0.048936 to 0.022891
- Extracted qMax range: 13,991.88 to 13,993.65
- Extracted R0 range: 0.17028 to 0.24369

The short extraction run primarily identified changes in R0. The very narrow qMax range indicates that qMax is weakly identifiable under this training budget.

## Bayesian Chronological Extrapolation

| Target | Macro test MAE | Macro test RMSE | 95% coverage | Mean 95% interval width |
| --- | ---: | ---: | ---: | ---: |
| Measured capacity (Ah) | 0.52360 | 0.57156 | 1.000 | 12.0020 Ah |
| qMax | 1,680.42 | 2,078.92 | 1.000 | 82,538.11 |
| R0 | 0.02857 | 0.03481 | 1.000 | 1.40692 |

## Interpretation

The complete variational Bayesian path now runs on real NASA data and produces posterior predictive samples. However, the default broad prior and short training budgets produce severely over-wide intervals. The 100% coverage is therefore not evidence of good calibration. Longer training, prior-scale sensitivity analysis, and calibration metrics are required before treating the uncertainty estimates as useful.

## Artifacts

- `reports/bayesian_aging_smoke.json`
- `reports/bayesian_capacity_eval.json`
- `reports/qmax_r0_extraction.json`
- `reports/bayesian_q_max_eval.json`
- `reports/bayesian_R_0_eval.json`
- `external/NASA_Hybrid_Bayesian_PINN/TF/training/q_max_R_0_aged_batt_1to8.npy`

## Next Step

Run prior-scale and training-budget sensitivity experiments, then evaluate interval calibration and sharpness. Continue the XJTU raw-data download and use measured temperature once available.
