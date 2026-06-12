import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_ROOT = PROJECT_ROOT / "external" / "NASA_Hybrid_Bayesian_PINN"
sys.path.insert(0, str(UPSTREAM_ROOT))
sys.path.insert(0, str(UPSTREAM_ROOT / "TF"))

import tensorflow as tf  # noqa: E402
from BatteryRNNCell import BatteryRNNCell  # noqa: E402


def main():
    tf.keras.backend.set_floatx("float64")
    cell = BatteryRNNCell(dt=1.0)
    state = cell.get_initial_state(batch_size=1, dtype=tf.float64)
    voltages = []
    for _ in range(10):
        output, next_state = cell(tf.constant([[1.0]], dtype=tf.float64), [state])
        state = next_state[0]
        voltages.append(float(output.numpy().reshape(-1)[0]))
    print(f"TensorFlow: {tf.__version__}")
    print(f"Initial-to-final voltage over 10 steps: {voltages[0]:.6f} -> {voltages[-1]:.6f}")
    print(f"Final state shape: {tuple(state.shape)}")


if __name__ == "__main__":
    main()
