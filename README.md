<p align="center">
  <h1 align="center">🎯 Sample-Efficient Hyperparameter Optimization Using PPO</h1>
  <p align="center">
    A reinforcement learning framework that learns to tune hyperparameters intelligently — achieving <strong>98.46% accuracy</strong> on MNIST while cutting expensive training evaluations by <strong>68.5%</strong>.
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?style=flat-square&logo=pytorch" alt="PyTorch">
  <img src="https://img.shields.io/badge/Stable--Baselines3-PPO-green?style=flat-square" alt="SB3">
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=flat-square" alt="License">
</p>

---

## 📖 Overview

Traditional hyperparameter optimization methods (grid search, random search) treat each trial independently, wasting computation on uninformed guesses. This project reframes HPO as a **sequential decision-making problem** and trains a PPO agent to learn an adaptive hyperparameter selection policy.

### Key Idea

Instead of blindly searching, an RL agent **observes** what hyperparameters were tried and how well they performed, then **decides** what to try next — getting smarter with every iteration.

```
State: [prev_lr, prev_batch_size, prev_optimizer, prev_accuracy, progress]
          ↓
    PPO Policy Network
          ↓
Action: [new_lr, new_batch_size, new_optimizer]
          ↓
    Train CNN → accuracy, time
          ↓
Reward: accuracy × 5 − 0.2 × time
```

### Three Efficiency Mechanisms

| Mechanism | What It Does | Impact |
|-----------|-------------|--------|
| 🌲 **Surrogate Model** | Random Forest predicts accuracy without training the CNN | Reduced real evals by **68.5%** (629 real out of 2000 steps) |
| ⏱️ **Early Stopping** | Terminates CNN training runs that plateau | Saves ~40% training time per bad configuration |
| 🔄 **Trajectory Reuse** | PPO trains 10 epochs per rollout (`n_epochs=10`) | 10× more learning per environment interaction |

---

## 📊 Results

### Performance Comparison

| Method | Best Accuracy | Real Evaluations | Time (s) |
|--------|:------------:|:----------------:|:--------:|
| **PPO (Ours)** | **0.9846** | 629 | ~3145 |
| Random Search | 0.9825 | 30 | 207 |
| Grid Search | 0.9758 | 36 | 243 |
| Bayesian (Optuna) | 0.9804 | 30 | 197 |

### Training Curves

<p align="center">
  <img src="results/reward_curve.png" width="48%" alt="PPO Reward Curve">
  <img src="results/accuracy_vs_trials.png" width="48%" alt="Accuracy vs Evaluations">
</p>
<p align="center">
  <img src="results/time_vs_accuracy.png" width="48%" alt="Time vs Accuracy">
</p>

### Best Hyperparameters Found

```
Method: PPO
  Learning Rate: 2.649 × 10⁻³
  Batch Size:    32
  Optimizer:     Adam
  Accuracy:      0.9846
```

---

## 🏗️ Architecture

```
RL_project/
├── main.py              # CLI entry point (train / evaluate / full / eval_agent)
├── model.py             # SmallCNN (2-conv + 2-FC) + train_and_evaluate()
├── env.py               # Gymnasium MDP environment (HyperparamEnv)
├── surrogate.py         # Random Forest surrogate model
├── train_rl.py          # PPO training with SB3 + logging callback
├── evaluation.py        # Baselines (Random, Grid, Bayesian) + plotting
├── requirements.txt     # Dependencies
├── checkpoints/         # Saved PPO model
├── logs/                # Per-episode training metrics (JSON)
├── results/             # Comparison plots + summary
└── data/                # MNIST dataset (auto-downloaded)
```

### Module Flow

```mermaid
graph TD
    A[main.py] --> B[train_rl.py]
    A --> C[evaluation.py]
    B --> D[env.py]
    D --> E[model.py]
    D --> F[surrogate.py]
    B --> G[SB3 PPO Agent]
    G -->|action| D
    D -->|obs, reward| G
    E -->|acc, time| D
    F -->|predicted acc| D
    C --> E
```

---

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/your-username/RL-HPO.git
cd RL-HPO
pip install -r requirements.txt
```

### Dependencies

```
torch
torchvision
gymnasium
stable-baselines3
scikit-learn
matplotlib
numpy
optuna
```

### Usage

```bash
# Full pipeline: Train PPO + Run baselines + Generate plots
python main.py --mode full

# Train PPO agent only
python main.py --mode train --timesteps 2000

# Run baseline methods only
python main.py --mode evaluate --trials 30

# Evaluate a trained agent deterministically
python main.py --mode eval_agent

# Disable surrogate model
python main.py --mode full --no_surrogate

# Custom configuration
python main.py --mode full --timesteps 4000 --epochs 5 --data_frac 0.2 --seed 42
```

### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--mode` | `full` | `train` \| `evaluate` \| `full` \| `eval_agent` |
| `--timesteps` | `2000` | Total PPO training timesteps |
| `--seed` | `42` | Random seed for reproducibility |
| `--epochs` | `5` | CNN training epochs per trial |
| `--data_frac` | `0.2` | Fraction of MNIST to use |
| `--trials` | `30` | Number of baseline trials |
| `--no_surrogate` | `False` | Disable surrogate model |

---

## 🔬 How It Works

### MDP Formulation

The hyperparameter search is modelled as an MDP where:

- **State** (5-dim, normalized to [0,1]): Previous learning rate, batch size, optimizer, validation accuracy, and episode progress
- **Action** (3-dim, continuous [0,1]): Decoded into learning rate (log-uniform 10⁻⁵ to 10⁻²), batch size ({32, 64, 128}), and optimizer ({Adam, SGD, RMSprop})
- **Reward**: `accuracy × 5.0 − 0.2 × min(training_time, 10.0)`
- **Episode**: 20 steps, 100 episodes total

### Surrogate Staging

The surrogate model's usage probability increases as more real data is collected:

| Real Samples | Surrogate Usage | Phase |
|:------------:|:--------------:|:-----:|
| < 20 | 0% | Pure exploration |
| 20–50 | 30% | Mixed mode |
| > 50 | 70% | Surrogate-heavy |

### PPO Configuration

| Parameter | Value |
|-----------|-------|
| Policy | MlpPolicy (2×64) |
| Trajectory reuse | 10 epochs/rollout |
| Clip range | 0.2 → 0.1 (linear decay) |
| GAE λ | 0.95 |
| Discount γ | 0.99 |
| Entropy coef | 0.01 |

---

## 📈 Key Findings

1. **PPO learns an effective HP selection strategy** — the reward curve shows clear convergence from ~57 to ~75 over 100 episodes
2. **Surrogate modelling is critical** — 68.5% of evaluations are handled by the Random Forest, saving substantial compute
3. **Best config found early** — Episode 10 discovers the optimal hyperparameters; remaining episodes refine the policy
4. **Small batch sizes win** — All methods converge on batch_size=32 as optimal for MNIST
5. **Trade-off exists** — RL achieves higher accuracy but at ~15× the wall-clock time of simple baselines

---

## 🔮 Future Work

- [ ] Scale to CIFAR-10 / ImageNet
- [ ] Neural surrogate models for better approximation
- [ ] Parallel multi-environment training (`n_envs > 1`)
- [ ] Transfer learning across datasets
- [ ] Expand HP search space (dropout, weight decay, schedulers)

---

## 📚 References

- Schulman et al. (2017). *Proximal Policy Optimization Algorithms*. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- Bergstra & Bengio (2012). *Random Search for Hyper-Parameter Optimization*. JMLR 13.
- Akiba et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework*. KDD 2019.
- Raffin et al. (2021). *Stable-Baselines3*. JMLR 22(268).

---

## 📄 License

This project is licensed under the MIT License.
