# Nascimento 2023 Hybrid Bayesian PINN Reproduction

Reproduction of Nascimento et al. (2023), *A framework for Li-ion battery
prognosis based on hybrid Bayesian physics-informed neural networks*.

## Status

- NASA Randomized Battery Usage data loading and preprocessing reproduced.
- Pure-physics and hybrid physics + MLP RNN paths verified.
- Strict masked voltage loss and modern Keras compatibility fixes implemented.
- qMax/R0 extracted from 343 reference-discharge sequences.
- Bayesian capacity, qMax, and R0 extrapolation evaluated.
- Prior-scale and training-budget sensitivity evaluated.

The Bayesian path is operational, but its predictive intervals remain
severely over-wide and should not be treated as calibrated.

## Data

Large datasets, papers, generated arrays, and model artifacts are excluded
from Git. See [DATA_DOWNLOADS.md](DATA_DOWNLOADS.md).

## Environment

The project was validated with Python 3.11, TensorFlow 2.21.0, TensorFlow
Probability 0.25.0, and the `tf_keras` compatibility backend.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Minimal Verification

```powershell
.\.venv\Scripts\python.exe src\smoke_engineering_model.py
.\.venv\Scripts\python.exe src\run_bayesian_capacity_eval.py --epochs 1 --draws 2 --batteries 1
```

See `reports/stage_4_nasa_mainline_acceptance.md` for the accepted scope and
scientific limitations.
