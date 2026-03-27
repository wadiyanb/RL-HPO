"""
surrogate.py — Surrogate reward model for HPO.

Uses a RandomForestRegressor to predict validation accuracy from hyperparameters,
reducing the need for expensive real model training.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor


class SurrogateModel:
    """
    Predicts validation accuracy from hyperparameter vectors.

    Input encoding (5-dim):
        [log10_lr, batch_size_normalized, optimizer_adam, optimizer_sgd, optimizer_rmsprop]
    """

    def __init__(self, min_samples: int = 20, retrain_interval: int = 10):
        self.model = RandomForestRegressor(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
        )
        self.min_samples = min_samples
        self.retrain_interval = retrain_interval

        self.X_data: list = []
        self.y_data: list = []
        self._fitted = False
        self._samples_since_last_fit = 0

    # ------------------------------------------------------------------
    # Encoding helpers
    # ------------------------------------------------------------------
    @staticmethod
    def encode_hyperparams(lr: float, batch_size: int, optimizer_name: str) -> np.ndarray:
        """
        Encode hyperparameters into a numeric vector for the surrogate.

        Returns a 5-dim vector:
            [log10_lr, batch_size_norm, is_adam, is_sgd, is_rmsprop]
        """
        log_lr = np.log10(lr)
        # Normalize log_lr to [0, 1] based on env.py limits
        log_lr_norm = (log_lr - (-5.0)) / (-2.0 - (-5.0))
        log_lr_norm = np.clip(log_lr_norm, 0.0, 1.0)

        # Normalize batch size: map {32, 64, 128} → approx [0, 1]
        bs_map = {32: 0.0, 64: 0.5, 128: 1.0}
        batch_norm = bs_map.get(batch_size, batch_size / 128.0)

        # One-hot encode optimizer
        opt_lower = optimizer_name.lower()
        one_hot = [
            1.0 if opt_lower == "adam" else 0.0,
            1.0 if opt_lower == "sgd" else 0.0,
            1.0 if opt_lower == "rmsprop" else 0.0,
        ]

        return np.array([log_lr_norm, batch_norm] + one_hot, dtype=np.float32)

    # ------------------------------------------------------------------
    # Data management
    # ------------------------------------------------------------------
    def add_sample(self, lr: float, batch_size: int, optimizer_name: str, accuracy: float):
        """Record a real training result."""
        x = self.encode_hyperparams(lr, batch_size, optimizer_name)
        self.X_data.append(x)
        self.y_data.append(accuracy)
        self._samples_since_last_fit += 1

        # Auto-retrain if enough new data
        if self.is_ready() and self._samples_since_last_fit >= self.retrain_interval:
            self._fit()

    def _fit(self):
        """Fit the surrogate on all collected data."""
        X = np.array(self.X_data)
        y = np.array(self.y_data)
        self.model.fit(X, y)
        self._fitted = True
        self._samples_since_last_fit = 0

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Manually fit the surrogate (for testing)."""
        self.model.fit(X, y)
        self._fitted = True
        self.X_data = list(X)
        self.y_data = list(y)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(self, lr: float, batch_size: int, optimizer_name: str) -> float:
        """Predict validation accuracy for given hyperparameters."""
        if not self._fitted:
            raise RuntimeError("Surrogate not fitted yet. Call add_sample() first.")
        x = self.encode_hyperparams(lr, batch_size, optimizer_name).reshape(1, -1)
        return float(self.model.predict(x)[0])

    def is_ready(self) -> bool:
        """Return True if enough real samples have been collected."""
        return len(self.X_data) >= self.min_samples

    def get_surrogate_probability(self) -> float:
        """
        Staged surrogate usage probability.

        < 20 real samples  → 0%   (always real training)
        20–50 samples      → 30%  (mix)
        > 50 samples       → 70%  (mostly surrogate)
        """
        n = len(self.X_data)
        if n < 20:
            return 0.0
        elif n <= 50:
            return 0.3
        else:
            return 0.7

    @property
    def num_samples(self) -> int:
        return len(self.X_data)


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    s = SurrogateModel(min_samples=5)
    # Simulate some data
    for i in range(10):
        lr = 10 ** np.random.uniform(-5, -2)
        bs = np.random.choice([32, 64, 128])
        opt = np.random.choice(["adam", "sgd", "rmsprop"])
        acc = np.random.uniform(0.8, 0.99)
        s.add_sample(lr, bs, opt, acc)

    print(f"Samples: {s.num_samples}, Ready: {s.is_ready()}")
    print(f"Surrogate prob: {s.get_surrogate_probability()}")

    pred = s.predict(1e-3, 64, "adam")
    print(f"Predicted accuracy: {pred:.4f}")
