"""
main.py — Entry point for Sample-Efficient PPO HPO.

Usage:
    python main.py --mode train          # Train PPO agent only
    python main.py --mode evaluate       # Run baselines only
    python main.py --mode full           # Train + baselines + plots
    python main.py --mode eval_agent     # Evaluate trained agent deterministically

Options:
    --timesteps   Total PPO training timesteps  (default: 2000)
    --seed        Random seed                   (default: 42)
    --epochs      CNN training epochs per trial  (default: 5)
    --data_frac   Fraction of MNIST to use       (default: 0.2)
    --trials      Number of baseline trials      (default: 30)
    --no_surrogate Disable surrogate model
"""

import argparse
import sys

from train_rl import train_ppo, evaluate_agent
from evaluation import run_all_baselines, plot_results


def main():
    parser = argparse.ArgumentParser(
        description="Sample-Efficient PPO for Hyperparameter Optimization"
    )
    parser.add_argument(
        "--mode", type=str, default="full",
        choices=["train", "evaluate", "full", "eval_agent"],
        help="Execution mode",
    )
    parser.add_argument("--timesteps", type=int, default=2000,
                        help="Total PPO training timesteps")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--epochs", type=int, default=5,
                        help="CNN training epochs per trial")
    parser.add_argument("--data_frac", type=float, default=0.2,
                        help="Fraction of MNIST training data to use")
    parser.add_argument("--trials", type=int, default=30,
                        help="Number of trials for baseline methods")
    parser.add_argument("--no_surrogate", action="store_true",
                        help="Disable surrogate model")
    args = parser.parse_args()

    rl_results = None
    baseline_results = []

    # --- Train PPO ---
    if args.mode in ("train", "full"):
        print("=" * 60)
        print("  PHASE: PPO Training")
        print("=" * 60)
        rl_results = train_ppo(
            total_timesteps=args.timesteps,
            seed=args.seed,
            use_surrogate=not args.no_surrogate,
            num_epochs=args.epochs,
            data_fraction=args.data_frac,
        )
        print()

    # --- Evaluate trained agent ---
    if args.mode == "eval_agent":
        print("=" * 60)
        print("  PHASE: Deterministic Agent Evaluation")
        print("=" * 60)
        eval_results = evaluate_agent(
            model_path="checkpoints/ppo_hpo_agent",
            num_episodes=5,
            seed=args.seed,
        )
        print(f"\nMean best acc: {eval_results['mean_best_accuracy']:.4f} "
              f"± {eval_results['std_best_accuracy']:.4f}")
        print(f"Overall best: {eval_results['overall_best_accuracy']:.4f}")
        print(f"Best HPs: {eval_results['overall_best_hps']}")
        return

    # --- Run baselines ---
    if args.mode in ("evaluate", "full"):
        print("=" * 60)
        print("  PHASE: Baseline Evaluation")
        print("=" * 60)
        baseline_results = run_all_baselines(
            n_trials=args.trials,
            num_epochs=args.epochs,
            data_fraction=args.data_frac,
            seed=args.seed,
        )

    # --- Generate plots ---
    if args.mode == "full" and (rl_results is not None or baseline_results):
        print("=" * 60)
        print("  PHASE: Generating Comparison Plots")
        print("=" * 60)
        summary = plot_results(rl_results, baseline_results)

        print("\n" + "=" * 60)
        print("  FINAL SUMMARY")
        print("=" * 60)
        if rl_results:
            print(f"  PPO (ours):     {rl_results['best_accuracy']:.4f} "
                  f"({rl_results['total_real_evals']} real evals, "
                  f"{rl_results['total_surrogate_evals']} surrogate)")
        for b in baseline_results:
            print(f"  {b['method']:18s}: {b['best_accuracy']:.4f} "
                  f"({b['n_real_evals']} evals, {b['total_time']:.1f}s)")
        print("=" * 60)


if __name__ == "__main__":
    main()
