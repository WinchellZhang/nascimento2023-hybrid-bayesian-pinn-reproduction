import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TF_ROOT = PROJECT_ROOT / "external" / "NASA_Hybrid_Bayesian_PINN" / "TF"
os.chdir(TF_ROOT)
sys.path.insert(0, str(TF_ROOT))

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
import tf_keras as keras  # noqa: E402
from aging_model_train import get_model  # noqa: E402


def main():
    reference = np.load("./training/input_data_refer_disc_batt_1to8.npy", allow_pickle=True).item()
    power = np.load("./training/input_data_power-hour_batt_1to8.npy", allow_pickle=True).item()
    sizes = reference["sizes"][0]
    initial_times = reference["init_time"][0]
    cumulative_energy = np.cumsum(power["power_time"][0]) / 3.6e6
    power_time_axis = power["time"][0]

    x = np.array(
        [cumulative_energy[np.argwhere(power_time_axis >= time)[0][0]] for time in initial_times],
        dtype="float32",
    )
    y = (np.asarray(sizes, dtype="float32") / 360.0)
    x = (x / x.max())[:, None]
    y_scale = y.max()
    y = (y / y_scale - 1.0)[:, None]

    model = get_model(batch_size=x.shape[0])
    negloglik = lambda true, distribution: -distribution.log_prob(true)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.01), loss=negloglik, run_eagerly=True)
    history = model.fit(x, y, epochs=20, verbose=0)
    draws = np.stack([model(x).mean().numpy().reshape(-1) for _ in range(20)])
    report = {
        "points": int(x.shape[0]),
        "initial_loss": float(history.history["loss"][0]),
        "final_loss": float(history.history["loss"][-1]),
        "mean_prediction_std": float(draws.std(axis=0).mean()),
    }
    output = PROJECT_ROOT / "reports" / "bayesian_aging_smoke.json"
    import json

    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
