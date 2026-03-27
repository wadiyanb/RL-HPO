"""
env.py — Gymnasium environment for RL-based hyperparameter optimization.

The agent selects hyperparameters (learning rate, batch size, optimizer) for
a small CNN trained on MNIST. The environment returns a reward based on the
achieved validation accuracy and training time.

Key design choices (from user feedback):
  - All actions are continuous [0, 1], decoded via log-scale / thresholds
  - LR range: 1e-2 → 1e-5
  - Batch sizes: {32, 64, 128}
  - Reward: new_acc * 5 - 0.2 * train_time
  - Surrogate usage is staged: 0% (<20) → 30% (20-50) → 70% (>50 samples)
  - State values normalized to [0, 1]
  - max_steps = 20
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from model import train_and_evaluate
from surrogate import SurrogateModel


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BATCH_SIZE_OPTIONS = [32, 64, 128]
OPTIMIZER_OPTIONS = ["adam", "sgd", "rmsprop"]

LR_LOG_MIN = -5.0   # log10(1e-5)
LR_LOG_MAX = -2.0   # log10(1e-2)

MAX_STEPS = 20
NUM_EPOCHS = 5


class HyperparamEnv(gym.Env):
    """
    RL environment for hyperparameter search.

    Observation (5-dim, all in [0, 1]):
        [lr_norm, batch_size_norm, optimizer_norm, prev_accuracy, step_ratio]

    Action (3-dim, all in [0, 1]):
        [lr_action, batch_size_action, optimizer_action]
        Decoded:
            lr      = 10^( LR_LOG_MIN + (LR_LOG_MAX - LR_LOG_MIN) * a[0] )
            bs      = {32 if a[1] < 0.33, 64 if a[1] < 0.67, 128}
            opt     = {adam if a[2] < 0.33, sgd if a[2] < 0.67, rmsprop}
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        use_surrogate: bool = True,
        max_steps: int = MAX_STEPS,
        num_epochs: int = NUM_EPOCHS,
        data_fraction: float = 0.2,
        seed: int = 42,
    ):
        super().__init__()

        self.use_surrogate = use_surrogate
        self.max_steps = max_steps
        self.num_epochs = num_epochs
        self.data_fraction = data_fraction
        self.env_seed = seed

        # Spaces — all continuous [0, 1]
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(5,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(3,), dtype=np.float32
        )

        # Surrogate model
        self.surrogate = SurrogateModel() if use_surrogate else None

        # Episode state
        self._step_count = 0
        self._prev_accuracy = 0.0
        self._prev_lr = 1e-3
        self._prev_bs_idx = 1       # 64
        self._prev_opt_idx = 0      # adam

        # Best-so-far tracking
        self.best_accuracy = 0.0
        self.best_hyperparams: dict = {}

        # Logging
        self.episode_log: list[dict] = []
        self.total_real_evals = 0
        self.total_surrogate_evals = 0

    # ------------------------------------------------------------------
    # Action decoding
    # ------------------------------------------------------------------
    @staticmethod
    def _decode_action(action: np.ndarray) -> tuple[float, int, str]:
        """Decode continuous [0,1]^3 action into (lr, batch_size, optimizer_name)."""
        a = np.clip(action, 0.0, 1.0)

        # Learning rate: log-uniform in [1e-5, 1e-2]
        log_lr = LR_LOG_MIN + (LR_LOG_MAX - LR_LOG_MIN) * a[0]
        lr = 10.0 ** log_lr

        # Batch size: threshold mapping
        if a[1] < 0.33:
            batch_size = 32
        elif a[1] < 0.67:
            batch_size = 64
        else:
            batch_size = 128

        # Optimizer: threshold mapping
        if a[2] < 0.33:
            optimizer_name = "adam"
        elif a[2] < 0.67:
            optimizer_name = "sgd"
        else:
            optimizer_name = "rmsprop"

        return lr, batch_size, optimizer_name

    # ------------------------------------------------------------------
    # State encoding
    # ------------------------------------------------------------------
    def _get_obs(self) -> np.ndarray:
        """Build normalized observation vector."""
        lr_norm = (np.log10(self._prev_lr) - LR_LOG_MIN) / (LR_LOG_MAX - LR_LOG_MIN)
        lr_norm = np.clip(lr_norm, 0.0, 1.0)

        bs_norm = self._prev_bs_idx / (len(BATCH_SIZE_OPTIONS) - 1)

        opt_norm = self._prev_opt_idx / (len(OPTIMIZER_OPTIONS) - 1)

        step_ratio = self._step_count / self.max_steps

        return np.array(
            [lr_norm, bs_norm, opt_norm, self._prev_accuracy, step_ratio],
            dtype=np.float32,
        )

    # ------------------------------------------------------------------
    # Core Gymnasium API
    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.env_seed = seed
        self.np_random = np.random.RandomState(self.env_seed)

        self._step_count = 0
        self._prev_accuracy = 0.0
        self._prev_lr = 1e-3
        self._prev_bs_idx = 1
        self._prev_opt_idx = 0
        self.episode_log = []

        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        lr, batch_size, optimizer_name = self._decode_action(action)

        # Decide: real training or surrogate?
        used_surrogate = False
        if (
            self.use_surrogate
            and self.surrogate is not None
            and self.surrogate.is_ready()
        ):
            prob = self.surrogate.get_surrogate_probability()
            if self.np_random.random() < prob:
                # Use surrogate
                accuracy = self.surrogate.predict(lr, batch_size, optimizer_name)
                accuracy = np.clip(accuracy, 0.0, 1.0)
                train_time = 0.1  # negligible time
                used_surrogate = True
                self.total_surrogate_evals += 1

        if not used_surrogate:
            # Real model training
            accuracy, train_time = train_and_evaluate(
                lr=lr,
                batch_size=batch_size,
                optimizer_name=optimizer_name,
                num_epochs=self.num_epochs,
                seed=self.env_seed + self._step_count,
                data_fraction=self.data_fraction,
            )
            self.total_real_evals += 1

            # Feed result to surrogate
            if self.surrogate is not None:
                self.surrogate.add_sample(lr, batch_size, optimizer_name, accuracy)

        # Reward: scaled accuracy with time penalty
        train_time = min(train_time, 10.0)
        reward = float(accuracy * 5.0 - 0.2 * train_time)

        # Best-so-far tracking
        if accuracy > self.best_accuracy:
            self.best_accuracy = accuracy
            self.best_hyperparams = {
                "lr": lr,
                "batch_size": batch_size,
                "optimizer": optimizer_name,
                "accuracy": accuracy,
            }

        # Update state
        self._prev_accuracy = accuracy
        self._prev_lr = lr
        self._prev_bs_idx = BATCH_SIZE_OPTIONS.index(batch_size)
        self._prev_opt_idx = OPTIMIZER_OPTIONS.index(optimizer_name)
        self._step_count += 1

        # Logging
        self.episode_log.append({
            "step": self._step_count,
            "lr": lr,
            "batch_size": batch_size,
            "optimizer": optimizer_name,
            "accuracy": accuracy,
            "reward": reward,
            "train_time": train_time,
            "surrogate": used_surrogate,
        })

        # Episode termination
        done = self._step_count >= self.max_steps
        truncated = False

        return self._get_obs(), reward, done, truncated, {
            "accuracy": accuracy,
            "best_accuracy": self.best_accuracy,
            "used_surrogate": used_surrogate,
            "train_time": train_time,
        }


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    env = HyperparamEnv(use_surrogate=False, max_steps=3, num_epochs=1)
    obs, _ = env.reset()
    print(f"Initial obs: {obs}  shape: {obs.shape}")

    for i in range(3):
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        print(f"Step {i+1}: reward={reward:.3f}, acc={info['accuracy']:.4f}, done={done}")

    print(f"\nBest accuracy: {env.best_accuracy:.4f}")
    print(f"Best HPs: {env.best_hyperparams}")
