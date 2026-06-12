import os
import sys
import argparse
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TF_ROOT = PROJECT_ROOT / "external" / "NASA_Hybrid_Bayesian_PINN" / "TF"
os.chdir(TF_ROOT)
sys.path.insert(0, str(TF_ROOT))

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from model import get_model  # noqa: E402


def masked_mse(y_true, y_pred):
    mask = tf.cast(tf.not_equal(y_true, 0.0), y_pred.dtype)
    squared = tf.square(y_true - y_pred) * mask
    return tf.reduce_sum(squared) / tf.maximum(tf.reduce_sum(mask), 1.0)


def masked_mae(y_true, y_pred):
    mask = tf.cast(tf.not_equal(y_true, 0.0), y_pred.dtype)
    absolute = tf.abs(y_true - y_pred) * mask
    return tf.reduce_sum(absolute) / tf.maximum(tf.reduce_sum(mask), 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--sequences", type=int, default=4)
    args = parser.parse_args()
    tf.keras.backend.set_floatx("float32")
    data = np.load("./training/input_data_refer_disc_batt_1to8.npy", allow_pickle=True).item()
    inputs = data["inputs"][: args.sequences].astype("float32")
    target = data["target"][: args.sequences].astype("float32")
    target = np.where(np.isfinite(target), target, 0.0)
    inputs = np.where(np.isfinite(inputs), inputs, 0.0)
    model = get_model(batch_input_shape=inputs.shape, dt=1.0, mlp=True, share_q_r=False, stateful=True, dtype="float32")
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    x_tensor = tf.convert_to_tensor(inputs)
    y_tensor = tf.convert_to_tensor(target[:, :, None])
    history = {"loss": [], "masked_mae": []}
    for epoch in range(1, args.epochs + 1):
        model.layers[0].reset_states()
        with tf.GradientTape() as tape:
            prediction = model(x_tensor, training=True)
            loss = masked_mse(y_tensor, prediction)
        gradients = tape.gradient(loss, model.trainable_variables)
        pairs = [(gradient, variable) for gradient, variable in zip(gradients, model.trainable_variables) if gradient is not None]
        optimizer.apply_gradients(pairs)
        mae = masked_mae(y_tensor, prediction)
        history["loss"].append(float(loss.numpy()))
        history["masked_mae"].append(float(mae.numpy()))
        print(f"Epoch {epoch}/{args.epochs} - loss: {loss.numpy():.8f} - masked_mae: {mae.numpy():.8f}")
    output = PROJECT_ROOT / "reports" / "nasa_training_smoke_metrics.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **history)
    print(f"Saved metrics to {output}")


if __name__ == "__main__":
    main()
