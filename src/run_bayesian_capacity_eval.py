import argparse
import json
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


def load_capacity_curves():
    reference = np.load("./training/input_data_refer_disc_batt_1to8.npy", allow_pickle=True).item()
    power = np.load("./training/input_data_power-hour_batt_1to8.npy", allow_pickle=True).item()
    curves = []
    for battery_index, (sizes, initial_times) in enumerate(zip(reference["sizes"], reference["init_time"])):
        cumulative_energy = np.cumsum(power["power_time"][battery_index]) / 3.6e6
        power_time_axis = power["time"][battery_index]
        x = np.array(
            [cumulative_energy[np.argwhere(power_time_axis >= time)[0][0]] for time in initial_times],
            dtype="float32",
        )
        y = np.asarray(sizes, dtype="float32") / 360.0
        curves.append((x, y))
    return curves


def evaluate_curve(x, y, epochs, draws, seed, prior_scale, learning_rate):
    split = max(3, int(len(x) * 0.8))
    split = min(split, len(x) - 1)
    x_scale = max(float(x[:split].max()), 1e-6)
    y_scale = max(float(y[:split].max()), 1e-6)
    x_norm = (x / x_scale)[:, None]
    y_norm = (y / y_scale - 1.0)[:, None]

    tf.random.set_seed(seed)
    np.random.seed(seed)
    model = get_model(batch_size=split, prior_scale=prior_scale)
    negloglik = lambda true, distribution: -distribution.log_prob(true)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=negloglik,
        run_eagerly=True,
    )
    history = model.fit(x_norm[:split], y_norm[:split], epochs=epochs, verbose=0)

    samples = []
    for _ in range(draws):
        samples.append(model(x_norm).sample().numpy().reshape(-1))
    samples = (np.stack(samples) + 1.0) * y_scale
    mean = samples.mean(axis=0)
    lower = np.quantile(samples, 0.025, axis=0)
    upper = np.quantile(samples, 0.975, axis=0)
    test = slice(split, None)
    error = mean[test] - y[test]
    return {
        "points": int(len(x)),
        "train_points": int(split),
        "test_points": int(len(x) - split),
        "initial_nll": float(history.history["loss"][0]),
        "final_nll": float(history.history["loss"][-1]),
        "test_mae_ah": float(np.mean(np.abs(error))),
        "test_rmse_ah": float(np.sqrt(np.mean(np.square(error)))),
        "test_95_coverage": float(np.mean((y[test] >= lower[test]) & (y[test] <= upper[test]))),
        "test_mean_interval_width_ah": float(np.mean(upper[test] - lower[test])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--batteries", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--prior-scale", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--output-name", default="bayesian_capacity_eval.json")
    args = parser.parse_args()

    results = []
    for battery_index, (x, y) in enumerate(load_capacity_curves()[: args.batteries]):
        metrics = evaluate_curve(
            x,
            y,
            args.epochs,
            args.draws,
            args.seed + battery_index,
            args.prior_scale,
            args.learning_rate,
        )
        metrics["battery"] = battery_index + 1
        results.append(metrics)
        print(json.dumps(metrics))

    summary = {
        "configuration": vars(args),
        "batteries": results,
        "macro_mean": {
            key: float(np.mean([item[key] for item in results]))
            for key in ("test_mae_ah", "test_rmse_ah", "test_95_coverage", "test_mean_interval_width_ah")
        },
    }
    output = PROJECT_ROOT / "reports" / args.output_name
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["macro_mean"]))


if __name__ == "__main__":
    main()
