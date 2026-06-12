# Stage 3: Prior-Scale and Training-Budget Calibration

Date: 2026-06-12 CST

## Goal

Determine whether the extremely wide posterior predictive intervals observed in the reproduced Bayesian aging model are caused mainly by the default prior scale, insufficient training, or the model/likelihood structure.

## Parameterized Evaluation

The capacity evaluation entry point now supports:

- `--prior-scale`
- `--learning-rate`
- `--epochs`
- `--draws`
- `--output-name`

All experiments use:

- Eight NASA batteries
- Chronological 80/20 train/test split per battery
- Posterior predictive sampling
- Macro-average test MAE, RMSE, 95% coverage, and interval width

## 100-Epoch Prior-Scale Scan

| Prior scale | Test MAE (Ah) | Test RMSE (Ah) | 95% coverage | Mean interval width (Ah) |
| ---: | ---: | ---: | ---: | ---: |
| 0.01 | 0.7407 | 0.7608 | 1.000 | 7.0777 |
| 0.05 | 0.6709 | 0.6920 | 1.000 | 7.3266 |
| 0.10 | 0.5872 | 0.6112 | 1.000 | 8.0384 |
| 0.50 | 0.5213 | 0.5667 | 1.000 | 11.4078 |
| 2.00 default | 0.5236 | 0.5716 | 1.000 | 12.0020 |

Tighter priors improve interval sharpness but harm point accuracy. None of the 100-epoch configurations are well calibrated.

## 500-Epoch Training-Budget Scan

| Prior scale | Test MAE (Ah) | Test RMSE (Ah) | 95% coverage | Mean interval width (Ah) |
| ---: | ---: | ---: | ---: | ---: |
| 0.10 | 0.5450 | 0.5549 | 1.000 | 4.9105 |
| 0.50 | 0.3869 | 0.4020 | 1.000 | 5.4856 |

Longer training substantially improves both point accuracy and interval sharpness. The best tested setting is `prior_scale=0.5`, 500 epochs.

## Interpretation

The calibration problem is not only a training-budget issue:

- Longer training reduces interval width.
- Prior-scale tuning changes the accuracy-sharpness tradeoff.
- Every tested setting still produces 100% test coverage.
- Even the best average 95% interval width, 5.49 Ah, remains much wider than the practical battery-capacity scale.

The reproduced variational Bayesian path is operational, but its posterior predictive uncertainty should not be treated as calibrated without redesigning the likelihood, prior hierarchy, or calibration procedure.

## Artifacts

- `reports/bayesian_capacity_prior001_e100.json`
- `reports/bayesian_capacity_prior005_e100.json`
- `reports/bayesian_capacity_prior01_e100.json`
- `reports/bayesian_capacity_prior05_e100.json`
- `reports/bayesian_capacity_prior01_e500.json`
- `reports/bayesian_capacity_prior05_e500.json`

## Next Step

Use the best tested configuration as the practical Bayesian reproduction reference, retain the calibration limitation explicitly, and complete the NASA project acceptance report.
