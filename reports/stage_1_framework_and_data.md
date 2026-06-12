# Stage 1: NASA Hybrid Bayesian PINN Framework and Data

Date: 2026-06-12 CST

## Acquired Resources

- Open-access paper: `papers/Nascimento_2023_Hybrid_Bayesian_PINN.pdf`
- Source code: `external/NASA_Hybrid_Bayesian_PINN/`
- NASA official Randomized Battery Usage dataset: `data/raw/NASA_Randomized_Battery_Usage.zip`
- Extracted required Uniform Distribution datasets under `external/data/`

## Verified Paths

- Physics RNN cell: `TF/BatteryRNNCell.py`
- Hybrid physics + MLP cell: `TF/BatteryRNNCell_mlp.py`
- Data loader: `TF/battery_data.py`
- Generated reference-discharge training data: `TF/training/input_data_refer_disc_batt_1to8.npy`

## Results

- Pure physics RNN smoke test succeeded: 10 constant-current steps changed terminal voltage from 4.170562 V to 4.082157 V.
- NASA loader successfully read RW1-RW12.
- Preprocessing generated an input tensor with shape `(343, 757, 1)`.
- Hybrid training smoke test completed for one epoch.
- Modern Keras now registers 6 trainable variables with 57 trainable parameters.
- A reliable explicit masked-training loop was implemented for ragged voltage sequences.
- In a four-sequence, 30-epoch run, masked MSE decreased from 0.069463 to 0.031007 and masked MAE decreased from 0.223870 to 0.148997.
- The cumulative-energy preprocessing path generated `input_data_power-hour_batt_1to8.npy` (about 202 MB).

## Compatibility Changes

- Replaced removed NumPy `np.asfarray`.
- Used object arrays for ragged discharge sequences.
- Updated Keras 3 `InputLayer` and RNN `state_size` compatibility.
- Replaced private TensorFlow `Layer` import with public Keras `Layer`.
- Removed a machine-specific initial-weight path fallback.
- Enabled eager execution for compatibility with upstream `.numpy()` calls.

## Limitation

The current one-epoch training run is a framework smoke test. Padding and temporal masking need to be reproduced exactly before its loss/MAE can be compared with the paper.

## Next Step

Generate qMax/R0 intermediate targets, reproduce one published training/evaluation path, then run the Bayesian ensemble and forecasting components.
