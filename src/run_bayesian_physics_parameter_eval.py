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
import aging_model_data as data  # noqa: E402


def evaluate_curve(x, y, epochs, draws, seed, prior_scale, learning_rate):
    split = max(3, min(int(len(x) * 0.8), len(x) - 1))
    x_scale = max(float(np.max(x[:split])), 1e-9)
    y_scale = max(float(np.max(np.abs(y[:split]))), 1e-9)
    x_norm = (x / x_scale)[:, None].astype("float32")
    y_norm = (y / y_scale - 1.0)[:, None].astype("float32")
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
    samples = np.stack([model(x_norm).sample().numpy().reshape(-1) for _ in range(draws)])
    samples = (samples + 1.0) * y_scale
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
        "test_mae": float(np.mean(np.abs(error))),
        "test_rmse": float(np.sqrt(np.mean(np.square(error)))),
        "test_95_coverage": float(np.mean((y[test] >= lower[test]) & (y[test] <= upper[test]))),
        "test_mean_interval_width": float(np.mean(upper[test] - lower[test])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=("q_max", "R_0"), required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--prior-scale", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--output-name")
    args = parser.parse_args()
    targets = data.q_max_ref if args.target == "q_max" else data.R_0_ref
    results = []
    for battery_index, (x, y) in enumerate(zip(data.cum_kWh_ref, targets)):
        metrics = evaluate_curve(
            np.asarray(x),
            np.asarray(y),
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
            for key in ("test_mae", "test_rmse", "test_95_coverage", "test_mean_interval_width")
        },
    }
    output = PROJECT_ROOT / "reports" / (args.output_name or f"bayesian_{args.target}_eval.json")
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["macro_mean"]))


if __name__ == "__main__":
    main()
