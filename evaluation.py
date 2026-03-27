"""
evaluation.py — Baselines and comparison plots for HPO.

Implements:
  - Random Search
  - Grid Search
  - Bayesian Optimization (Optuna TPE)
  - Comparison plots
"""

import os
import time
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import train_and_evaluate

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False


# ---------------------------------------------------------------------------
# Search spaces
# ---------------------------------------------------------------------------
LR_RANGE = (1e-5, 1e-2)
BATCH_SIZES = [32, 64, 128]
OPTIMIZERS = ["adam", "sgd", "rmsprop"]


# ---------------------------------------------------------------------------
# Random Search
# ---------------------------------------------------------------------------
def random_search(
    n_trials: int = 30,
    num_epochs: int = 5,
    data_fraction: float = 0.2,
    seed: int = 42,
) -> dict:
    """Run random hyperparameter search."""
    rng = np.random.RandomState(seed)
    results = []
    best_acc = 0.0
    best_hps = {}
    total_time = 0.0

    print(f"Random Search ({n_trials} trials)")
    for i in range(n_trials):
        lr = 10 ** rng.uniform(np.log10(LR_RANGE[0]), np.log10(LR_RANGE[1]))
        bs = int(rng.choice(BATCH_SIZES))
        opt = str(rng.choice(OPTIMIZERS))

        acc, t = train_and_evaluate(
            lr=lr, batch_size=bs, optimizer_name=opt,
            num_epochs=num_epochs, seed=seed + i, data_fraction=data_fraction,
        )
        total_time += t

        if acc > best_acc:
            best_acc = acc
            best_hps = {"lr": lr, "batch_size": bs, "optimizer": opt}

        results.append({
            "trial": i + 1, "lr": lr, "batch_size": bs, "optimizer": opt,
            "accuracy": acc, "time": t, "best_so_far": best_acc,
        })
        print(f"  Trial {i+1:3d}: acc={acc:.4f}, best={best_acc:.4f}")

    return {
        "method": "Random Search",
        "trials": results,
        "best_accuracy": best_acc,
        "best_hyperparams": best_hps,
        "total_time": total_time,
        "n_real_evals": n_trials,
    }


# ---------------------------------------------------------------------------
# Grid Search
# ---------------------------------------------------------------------------
def grid_search(
    num_epochs: int = 5,
    data_fraction: float = 0.2,
    seed: int = 42,
) -> dict:
    """Run grid search over a predefined grid."""
    lr_grid = [1e-5, 1e-4, 1e-3, 1e-2]
    results = []
    best_acc = 0.0
    best_hps = {}
    total_time = 0.0
    trial_num = 0

    print(f"Grid Search ({len(lr_grid) * len(BATCH_SIZES) * len(OPTIMIZERS)} combos)")
    for lr in lr_grid:
        for bs in BATCH_SIZES:
            for opt in OPTIMIZERS:
                trial_num += 1
                acc, t = train_and_evaluate(
                    lr=lr, batch_size=bs, optimizer_name=opt,
                    num_epochs=num_epochs, seed=seed, data_fraction=data_fraction,
                )
                total_time += t

                if acc > best_acc:
                    best_acc = acc
                    best_hps = {"lr": lr, "batch_size": bs, "optimizer": opt}

                results.append({
                    "trial": trial_num, "lr": lr, "batch_size": bs,
                    "optimizer": opt, "accuracy": acc, "time": t,
                    "best_so_far": best_acc,
                })
                print(f"  Trial {trial_num:3d}: lr={lr:.0e}, bs={bs}, "
                      f"opt={opt}, acc={acc:.4f}, best={best_acc:.4f}")

    return {
        "method": "Grid Search",
        "trials": results,
        "best_accuracy": best_acc,
        "best_hyperparams": best_hps,
        "total_time": total_time,
        "n_real_evals": trial_num,
    }


# ---------------------------------------------------------------------------
# Bayesian Optimization (Optuna)
# ---------------------------------------------------------------------------
def bayesian_search(
    n_trials: int = 30,
    num_epochs: int = 5,
    data_fraction: float = 0.2,
    seed: int = 42,
) -> dict:
    """Run Bayesian optimization using Optuna TPE sampler."""
    if not HAS_OPTUNA:
        print("Optuna not installed — skipping Bayesian search")
        return {
            "method": "Bayesian (Optuna)",
            "trials": [],
            "best_accuracy": 0.0,
            "best_hyperparams": {},
            "total_time": 0.0,
            "n_real_evals": 0,
        }

    results = []
    best_acc_tracker = [0.0]
    total_time_tracker = [0.0]

    def objective(trial):
        lr = trial.suggest_float("lr", LR_RANGE[0], LR_RANGE[1], log=True)
        bs = trial.suggest_categorical("batch_size", BATCH_SIZES)
        opt = trial.suggest_categorical("optimizer", OPTIMIZERS)

        acc, t = train_and_evaluate(
            lr=lr, batch_size=bs, optimizer_name=opt,
            num_epochs=num_epochs, seed=seed + trial.number,
            data_fraction=data_fraction,
        )
        total_time_tracker[0] += t
        best_acc_tracker[0] = max(best_acc_tracker[0], acc)

        results.append({
            "trial": trial.number + 1, "lr": lr, "batch_size": bs,
            "optimizer": opt, "accuracy": acc, "time": t,
            "best_so_far": best_acc_tracker[0],
        })
        print(f"  Trial {trial.number+1:3d}: acc={acc:.4f}, best={best_acc_tracker[0]:.4f}")
        return acc

    print(f"Bayesian Search / Optuna ({n_trials} trials)")
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    return {
        "method": "Bayesian (Optuna)",
        "trials": results,
        "best_accuracy": study.best_value,
        "best_hyperparams": study.best_params,
        "total_time": total_time_tracker[0],
        "n_real_evals": n_trials,
    }


# ---------------------------------------------------------------------------
# Run all baselines
# ---------------------------------------------------------------------------
def run_all_baselines(
    n_trials: int = 30,
    num_epochs: int = 5,
    data_fraction: float = 0.2,
    seed: int = 42,
) -> list[dict]:
    """Run all baseline methods and return results."""
    baselines = []

    baselines.append(random_search(n_trials, num_epochs, data_fraction, seed))
    print()
    baselines.append(grid_search(num_epochs, data_fraction, seed))
    print()
    baselines.append(bayesian_search(n_trials, num_epochs, data_fraction, seed))
    print()

    return baselines


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_results(
    rl_results: dict,
    baseline_results: list[dict],
    save_dir: str = "results",
):
    """Generate comparison plots and save them."""
    os.makedirs(save_dir, exist_ok=True)

    # --- Plot 1: Best accuracy vs number of trials ---
    fig, ax = plt.subplots(figsize=(10, 6))

    # RL results
    if rl_results and "episode_data" in rl_results:
        best_so_far = []
        x_rl = []
        current_best = 0.0
        for ep_data in rl_results["episode_data"]:
            current_best = max(current_best, ep_data["best_accuracy"])
            best_so_far.append(current_best)
            x_rl.append(ep_data["real_evals"])
        
        ax.plot(x_rl, best_so_far, "o-", linewidth=2, markersize=4,
                label=f"PPO (ours) — {rl_results.get('best_accuracy', 0):.4f}")
    elif rl_results and "episode_accuracies" in rl_results:
        ep_accs = rl_results["episode_accuracies"]
        best_so_far = []
        current_best = 0.0
        for a in ep_accs:
            current_best = max(current_best, a)
            best_so_far.append(current_best)
        # Convert episodes to approximate real evals
        evals_per_ep = 20  # max_steps
        x_rl = [i * evals_per_ep for i in range(1, len(best_so_far) + 1)]
        ax.plot(x_rl, best_so_far, "o-", linewidth=2, markersize=4,
                label=f"PPO (ours) — {rl_results.get('best_accuracy', 0):.4f}")

    for baseline in baseline_results:
        if baseline["trials"]:
            trials = baseline["trials"]
            x = [t["trial"] for t in trials]
            y = [t["best_so_far"] for t in trials]
            ax.plot(x, y, "s-", linewidth=1.5, markersize=3,
                    label=f"{baseline['method']} — {baseline['best_accuracy']:.4f}")

    ax.set_xlabel("Number of Real Training Evaluations", fontsize=12)
    ax.set_ylabel("Best Validation Accuracy", fontsize=12)
    ax.set_title("HPO Method Comparison: Accuracy vs Evaluations", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "accuracy_vs_trials.png"), dpi=150)
    plt.close(fig)

    # --- Plot 2: Time vs final accuracy ---
    fig, ax = plt.subplots(figsize=(8, 6))

    methods = []
    times = []
    accs = []

    if rl_results:
        methods.append("PPO (ours)")
        # Approximate total real training time from real evals
        real_evals = rl_results.get("total_real_evals", 0)
        # Rough estimate: ~5s per real eval
        times.append(real_evals * 5)
        accs.append(rl_results.get("best_accuracy", 0))

    for baseline in baseline_results:
        methods.append(baseline["method"])
        times.append(baseline["total_time"])
        accs.append(baseline["best_accuracy"])

    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]
    for i, (m, t, a) in enumerate(zip(methods, times, accs)):
        ax.bar(m, a, color=colors[i % len(colors)], alpha=0.8)
        ax.text(i, a + 0.002, f"{a:.4f}\n({t:.0f}s)", ha="center", fontsize=9)

    ax.set_ylabel("Best Validation Accuracy", fontsize=12)
    ax.set_title("Final Accuracy & Training Time Comparison", fontsize=14)
    ax.set_ylim(0.9, 1.0)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "time_vs_accuracy.png"), dpi=150)
    plt.close(fig)

    # --- Plot 3: RL reward curve ---
    if rl_results and "episode_rewards" in rl_results:
        fig, ax = plt.subplots(figsize=(10, 5))
        rewards = rl_results["episode_rewards"]
        ax.plot(rewards, "b-", alpha=0.4, linewidth=1, label="Raw")
        # Smoothed
        window = min(5, len(rewards))
        if window > 1:
            smoothed = np.convolve(rewards, np.ones(window)/window, mode="valid")
            ax.plot(range(window-1, len(rewards)), smoothed, "r-",
                    linewidth=2, label=f"Smoothed (w={window})")
        ax.set_xlabel("Episode", fontsize=12)
        ax.set_ylabel("Episode Reward", fontsize=12)
        ax.set_title("PPO Training Reward Curve", fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, "reward_curve.png"), dpi=150)
        plt.close(fig)

    print(f"Plots saved to {save_dir}/")

    # Save summary JSON
    summary = {
        "rl": {
            "best_accuracy": rl_results.get("best_accuracy", 0) if rl_results else 0,
            "best_hps": rl_results.get("best_hyperparams", {}) if rl_results else {},
            "real_evals": rl_results.get("total_real_evals", 0) if rl_results else 0,
            "surrogate_evals": rl_results.get("total_surrogate_evals", 0) if rl_results else 0,
        },
        "baselines": [
            {
                "method": b["method"],
                "best_accuracy": b["best_accuracy"],
                "best_hps": b["best_hyperparams"],
                "total_time": b["total_time"],
                "n_real_evals": b["n_real_evals"],
            }
            for b in baseline_results
        ],
    }
    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    return summary


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    results = random_search(n_trials=3, num_epochs=1, data_fraction=0.1, seed=42)
    print(f"\nBest: {results['best_accuracy']:.4f} | Time: {results['total_time']:.1f}s")
