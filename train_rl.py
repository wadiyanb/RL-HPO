"""
train_rl.py — PPO training for hyperparameter optimization.

Features:
  - SB3 PPO with n_epochs=10 (trajectory reuse)
  - Adaptive clip scheduling: linear decay from 0.2 → 0.1
  - Seed control for reproducibility
  - Logging callback for per-episode metrics
  - Deterministic evaluation mode
"""

import os
import json
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed

from env import HyperparamEnv


# ---------------------------------------------------------------------------
# Adaptive clip schedule
# ---------------------------------------------------------------------------
def linear_clip_schedule(initial_clip: float = 0.2, final_clip: float = 0.1):
    """
    Returns a callable schedule: clip = initial - (initial - final) * progress.
    SB3 passes `progress_remaining` ∈ [1, 0] to the schedule function.
    """
    def schedule(progress_remaining: float) -> float:
        return final_clip + (initial_clip - final_clip) * progress_remaining
    return schedule


# ---------------------------------------------------------------------------
# Logging callback
# ---------------------------------------------------------------------------
class HPOLoggingCallback(BaseCallback):
    """Logs per-episode metrics: reward, accuracy, HPs, surrogate usage."""

    def __init__(self, log_dir: str = "logs", verbose: int = 1):
        super().__init__(verbose)
        self.log_dir = log_dir
        self.episode_rewards: list[float] = []
        self.episode_accuracies: list[float] = []
        self.episode_data: list[dict] = []
        self._current_episode_reward = 0.0
        self._current_episode_best_acc = 0.0

    def _on_training_start(self):
        os.makedirs(self.log_dir, exist_ok=True)

    def _on_step(self) -> bool:
        # Accumulate reward
        reward = self.locals.get("rewards", [0])[0]
        self._current_episode_reward += reward

        info = self.locals.get("infos", [{}])[0]
        if "best_accuracy" in info:
            self._current_episode_best_acc = max(
                self._current_episode_best_acc, info["best_accuracy"]
            )

        # Check for episode end
        dones = self.locals.get("dones", [False])
        if dones[0]:
            self.episode_rewards.append(self._current_episode_reward)
            self.episode_accuracies.append(self._current_episode_best_acc)

            env = self.training_env.envs[0].unwrapped
            ep_data = {
                "episode": len(self.episode_rewards),
                "total_reward": self._current_episode_reward,
                "best_accuracy": self._current_episode_best_acc,
                "real_evals": getattr(env, 'total_real_evals', 0),
                "surrogate_evals": getattr(env, 'total_surrogate_evals', 0),
                "best_hps": getattr(env, 'best_hyperparams', {}),
            }
            self.episode_data.append(ep_data)

            if self.verbose:
                print(
                    f"  Episode {ep_data['episode']:3d} | "
                    f"Reward: {ep_data['total_reward']:7.2f} | "
                    f"Best Acc: {ep_data['best_accuracy']:.4f} | "
                    f"Real: {ep_data['real_evals']} | "
                    f"Surrogate: {ep_data['surrogate_evals']}"
                )

            self._current_episode_reward = 0.0
            self._current_episode_best_acc = 0.0

        return True

    def _on_training_end(self):
        log_path = os.path.join(self.log_dir, "training_log.json")
        with open(log_path, "w") as f:
            json.dump(self.episode_data, f, indent=2, default=str)
        if self.verbose:
            print(f"\nTraining log saved to {log_path}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_ppo(
    total_timesteps: int = 2000,
    seed: int = 42,
    use_surrogate: bool = True,
    num_epochs: int = 5,
    data_fraction: float = 0.2,
    save_dir: str = "checkpoints",
    log_dir: str = "logs",
    verbose: int = 1,
) -> dict:
    """
    Train PPO agent for hyperparameter optimization.

    Returns
    -------
    dict with keys:
        'episode_rewards', 'episode_accuracies', 'best_accuracy',
        'best_hyperparams', 'total_real_evals', 'total_surrogate_evals',
        'model_path'
    """
    # Seed everything
    set_random_seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    from stable_baselines3.common.env_util import make_vec_env

    # Create environment
    env = make_vec_env(
        lambda: HyperparamEnv(
            use_surrogate=use_surrogate,
            max_steps=20,
            num_epochs=num_epochs,
            data_fraction=data_fraction,
            seed=seed,
        ),
        n_envs=1,
        seed=seed,
    )

    # Callback
    callback = HPOLoggingCallback(log_dir=log_dir, verbose=verbose)

    # PPO agent with adaptive clip scheduling
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=20,           # = max_steps per episode (collect 1 full episode)
        batch_size=20,         # process full rollout in one batch
        n_epochs=10,           # trajectory reuse: train 10 epochs per rollout
        learning_rate=3e-4,
        clip_range=linear_clip_schedule(0.2, 0.1),  # adaptive clip decay
        ent_coef=0.01,         # encourage exploration
        vf_coef=0.5,
        gamma=0.99,
        gae_lambda=0.95,
        verbose=0,
        seed=seed,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    if verbose:
        print(f"Training PPO for {total_timesteps} timesteps...")
        print(f"  Surrogate: {'ON (staged)' if use_surrogate else 'OFF'}")
        print(f"  Clip schedule: 0.2 → 0.1 (linear)")
        print(f"  n_epochs: 10 (trajectory reuse)")
        print(f"  Seed: {seed}")
        print()

    # Train
    model.learn(total_timesteps=total_timesteps, callback=callback)

    # Save model
    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, "ppo_hpo_agent")
    model.save(model_path)

    unwrapped_env = env.envs[0].unwrapped

    results = {
        "episode_rewards": callback.episode_rewards,
        "episode_accuracies": callback.episode_accuracies,
        "episode_data": callback.episode_data,
        "best_accuracy": unwrapped_env.best_accuracy,
        "best_hyperparams": unwrapped_env.best_hyperparams,
        "total_real_evals": unwrapped_env.total_real_evals,
        "total_surrogate_evals": unwrapped_env.total_surrogate_evals,
        "model_path": model_path,
    }

    if verbose:
        print(f"\n{'='*60}")
        print(f"Training complete!")
        print(f"  Best accuracy:     {results['best_accuracy']:.4f}")
        print(f"  Best HPs:          {results['best_hyperparams']}")
        print(f"  Real evaluations:  {results['total_real_evals']}")
        print(f"  Surrogate evals:   {results['total_surrogate_evals']}")
        print(f"  Model saved to:    {model_path}")
        print(f"{'='*60}")

    return results


# ---------------------------------------------------------------------------
# Deterministic evaluation
# ---------------------------------------------------------------------------
def evaluate_agent(
    model_path: str = "checkpoints/ppo_hpo_agent",
    num_episodes: int = 5,
    seed: int = 42,
) -> dict:
    """
    Run the trained agent deterministically (no exploration) and report
    the best hyperparameters found.
    """
    env = HyperparamEnv(
        use_surrogate=False,   # use real training for final eval
        max_steps=20,
        num_epochs=5,
        seed=seed,
    )

    model = PPO.load(model_path)

    all_best_acc = []
    all_best_hps = []

    for ep in range(num_episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)

        all_best_acc.append(env.best_accuracy)
        all_best_hps.append(env.best_hyperparams.copy())
        print(f"  Eval episode {ep+1}: best_acc={env.best_accuracy:.4f}, "
              f"HPs={env.best_hyperparams}")

    best_idx = int(np.argmax(all_best_acc))

    return {
        "mean_best_accuracy": float(np.mean(all_best_acc)),
        "std_best_accuracy": float(np.std(all_best_acc)),
        "overall_best_accuracy": all_best_acc[best_idx],
        "overall_best_hps": all_best_hps[best_idx],
    }


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    results = train_ppo(total_timesteps=100, seed=42, use_surrogate=False,
                        num_epochs=1, data_fraction=0.1)
    print("\n--- Deterministic Evaluation ---")
    eval_results = evaluate_agent(num_episodes=2, seed=42)
    print(f"Mean best acc: {eval_results['mean_best_accuracy']:.4f}")
