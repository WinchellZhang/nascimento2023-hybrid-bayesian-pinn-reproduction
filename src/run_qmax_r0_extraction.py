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
from model import get_model  # noqa: E402


def masked_mse(y_true, y_pred, mask):
    squared = tf.square(y_true - y_pred) * mask
    return tf.reduce_sum(squared) / tf.maximum(tf.reduce_sum(mask), 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--sequences", type=int, default=343)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)
    data = np.load("./training/input_data_refer_disc_batt_1to8.npy", allow_pickle=True).item()
    count = min(args.sequences, data["inputs"].shape[0])
    inputs = np.asarray(data["inputs"][:count], dtype="float32")
    target = np.asarray(data["target"][:count], dtype="float32")
    time = np.asarray(data["time"][:count], dtype="float32")
    valid = np.isfinite(target) & (target >= 3.2)
    inputs = np.where(np.isfinite(inputs), inputs, 0.0)
    target = np.where(valid, target, 0.0)

    q_max_base = 1.0e3
    r_0_base = 1.0e1
    dt = float(time[0, 3] - time[0, 2])
    model = get_model(
        batch_input_shape=inputs.shape,
        dt=dt,
        mlp=True,
        mlp_trainable=True,
        share_q_r=False,
        q_max_base=q_max_base,
        R_0_base=r_0_base,
        dtype="float32",
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=args.learning_rate)
    x_tensor = tf.convert_to_tensor(inputs)
    y_tensor = tf.convert_to_tensor(target[:, :, None])
    mask_tensor = tf.convert_to_tensor(valid[:, :, None], dtype=tf.float32)
    history = []

    for epoch in range(1, args.epochs + 1):
        with tf.GradientTape() as tape:
            prediction = model(x_tensor, training=True)
            loss = masked_mse(y_tensor, prediction, mask_tensor)
        gradients = tape.gradient(loss, model.trainable_variables)
        pairs = [(gradient, variable) for gradient, variable in zip(gradients, model.trainable_variables) if gradient is not None]
        optimizer.apply_gradients(pairs)
        value = float(loss.numpy())
        history.append(value)
        print(f"Epoch {epoch}/{args.epochs} - masked_mse: {value:.8f}")

    cell = model.layers[0].cell
    q_max = np.asarray(cell.qMax.numpy() * cell.qMaxBASE.numpy())
    r_0 = np.asarray(cell.Ro.numpy() * cell.RoBASE.numpy())
    output = TF_ROOT / "training" / "q_max_R_0_aged_batt_1to8.npy"
    np.save(output, {"time": time[:, 0], "q_max": q_max, "R_0": r_0})
    metrics = {
        "configuration": vars(args),
        "sequences": int(count),
        "valid_points": int(valid.sum()),
        "initial_masked_mse": history[0],
        "final_masked_mse": history[-1],
        "q_max_range": [float(q_max.min()), float(q_max.max())],
        "R_0_range": [float(r_0.min()), float(r_0.max())],
        "trainable_variables": len(model.trainable_variables),
    }
    report = PROJECT_ROOT / "reports" / "qmax_r0_extraction.json"
    report.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
