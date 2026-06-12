# Nascimento 2023 Hybrid Bayesian PINN Mainline Acceptance

Date: 2026-06-12 CST

## Reproduction Scope

The NASA/Nascimento 2023 Hybrid Bayesian PINN project is considered reproduced at the framework, real-data training, physical-parameter extraction, Bayesian aging, and uncertainty-evaluation level.

Completed:

- Open-access paper acquired.
- NASA source repository cloned.
- Official NASA Randomized Battery Usage dataset acquired and extracted.
- Required RW1-RW12 data loaded.
- Pure physics battery RNN verified.
- Hybrid physics + MLP RNN training path verified.
- Strict masked voltage loss implemented for ragged sequences.
- Cumulative-energy preprocessing reproduced.
- Modern TensorFlow/Keras compatibility fixes implemented.
- `qMax` and `R0` registration defect fixed.
- `qMax` / `R0` extracted from all 343 reference-discharge sequences.
- Variational Bayesian aging model restored under modern TensorFlow Probability.
- Capacity, qMax, and R0 chronological extrapolation evaluated.
- Prior-scale and training-budget sensitivity evaluated.

## Key Results

Physics/hybrid path:

- Pure physics voltage: 4.170562 V to 4.082157 V over 10 constant-current steps.
- Four-sequence, 30-epoch masked hybrid training:
  - MSE: 0.069463 to 0.031007
  - MAE: 0.223870 to 0.148997
- Full qMax/R0 extraction:
  - 343 sequences
  - 189,378 valid voltage points
  - Masked MSE: 0.048936 to 0.022891

Best tested Bayesian capacity setting:

- Prior scale: 0.5
- Epochs: 500
- Draws: 200
- Test MAE: 0.3869 Ah
- Test RMSE: 0.4020 Ah
- 95% coverage: 1.000
- Mean interval width: 5.4856 Ah

## Important Reproduction Findings

1. TensorFlow Probability layers required a consistent `tf_keras` backend under the installed modern stack.
2. The upstream `qMax` and `R0` values were created as untracked raw `tf.Variable` objects and did not enter the modern Keras optimizer. Registering them with constrained `add_weight` increased trainable variables from 6 to 8.
3. The Bayesian uncertainty path runs and produces posterior predictive samples, but the resulting intervals remain severely over-wide and under-sharp.

## Acceptance Decision

The NASA Hybrid Bayesian PINN mainline is accepted as complete for this project phase. The framework and Bayesian paths are reproducible on real NASA data, with the uncertainty-calibration limitation explicitly documented rather than hidden.

## Evidence

- `reports/stage_1_framework_and_data.md`
- `reports/stage_2_bayesian_aging_reproduction.md`
- `reports/stage_3_prior_scale_calibration.md`
- `reports/nasa_training_smoke_metrics.npz`
- `reports/qmax_r0_extraction.json`
- `reports/bayesian_capacity_prior05_e500.json`
- `reports/bayesian_q_max_eval.json`
- `reports/bayesian_R_0_eval.json`
