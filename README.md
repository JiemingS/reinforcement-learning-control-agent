<!-- # Reinforcement Learning Agent for Control Tasks

A clean NumPy-based reinforcement learning project that implements an online Actor-Critic agent with eligibility traces and Fourier basis features for continuous-state control tasks.

This project currently supports two classic Gymnasium environments:
- `CartPole-v1`
- `MountainCar-v0` -->

# Reinforcement Learning Control Agent (Actor-Critic)

> 🚀 A modular Actor-Critic RL system achieving **stable convergence on CartPole (solved)** and improving MountainCar performance from **~-200 to ~-130**, using Fourier basis and eligibility traces.

An end-to-end reinforcement learning project implementing an **online Actor-Critic agent with eligibility traces** and **Fourier basis feature representation** for continuous-state control tasks.

🚀 This project demonstrates:
- Stable learning on **CartPole-v1 (solved)**
- Improved performance on **MountainCar-v0** with exploration optimization
- Modular RL pipeline with configurable training and reproducible experiments

---

## 🎬 Demo

### CartPole (Solved)
![CartPole Demo](videos/cartpole_v1-episode-0.gif)

### MountainCar
![MountainCar Demo](videos/mountaincar_v0-episode-0.gif)

---

## 💡 Why This Project Matters

- Uses **Actor-Critic with eligibility traces** to improve learning efficiency over standard TD methods
- Applies **Fourier basis features** to handle continuous state spaces without neural networks
- Demonstrates **exploration-exploitation tradeoff tuning** via temperature annealing
- Built as a **modular RL system**, not a one-off script

## ⚙️ Technical Highlights
- Fourier basis feature transformation for continuous states
- Temperature-scaled softmax actor for discrete-action policies
- Linear critic for value estimation
- Eligibility traces for both actor and critic
- Online step-by-step updates
- JSON-based training configuration
- Optional temperature annealing for improved exploration
- Multi-seed experiment script for aggregate evaluation
- Reward logging and curve plotting
- Best-model tracking and restoration after training
- Post-training greedy evaluation with optional video recording

## Project Structure
```text
Reinforcement Learning Agent for Control Tasks/
├── configs/
│   └── actor_critic_configs.json
├── rl/
│   ├── agents/
│   │   └── actor_critic_agent.py
│   ├── features/
│   │   └── fourier_basis.py
│   ├── policies/
│   │   └── softmax_policy.py
│   └── value_functions/
│       └── value_function.py
├── scripts/
│   ├── train_actor_critic.py
│   └── run_multi_seed_experiment.py
├── results/
├── requirements.txt
├── README.md
└── README_cn.md
```

## Installation
Install the required packages into your virtual environment:

```powershell
.\.venv\Scripts\pip.exe install -r requirements.txt
```

The dependency list includes `moviepy` and `pygame-ce` so evaluation video recording works on this Python version.

## Configuration
Training hyperparameters live in [configs/actor_critic_configs.json](configs/actor_critic_configs.json).

The config file controls:
- learning rates
- discount factor
- trace decay values
- Fourier normalization bounds
- initial temperature
- final temperature for annealing
- number of episodes used for temperature annealing

## How to Train
Run training from the project root with module execution:

```powershell
.\.venv\Scripts\python.exe -m scripts.train_actor_critic --env CartPole-v1 --episodes 700 --plot-path .\results\cartpole_long.png
.\.venv\Scripts\python.exe -m scripts.train_actor_critic --env MountainCar-v0 --episodes 1000 --plot-path .\results\mountaincar_long.png
```

Useful arguments:
- `--env`: `CartPole-v1` or `MountainCar-v0`
- `--episodes`: number of training episodes
- `--order`: Fourier basis order, default `3`
- `--seed`: random seed, default `0`
- `--config-path`: path to the JSON config file
- `--plot-path`: output path for the reward plot
- `--record-video`: record one greedy evaluation episode after training
- `--video-dir`: directory for saved videos, default `videos/`
- `--render`: render the environment during training

## Temperature Annealing
`MountainCar-v0` now uses temperature annealing to improve exploration early in training and become more selective later.

Current default schedule:
- start temperature: `3.0`
- end temperature: `1.25`
- anneal duration: `700` episodes

The training script prints the current temperature every 50 episodes.

## Multi-Seed Experiments
You can run multiple seeds and aggregate the results:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_multi_seed_experiment --env MountainCar-v0 --episodes 400 --seeds 0 1 2 --plot-path .\results\mountaincar_multi_seed.png --summary-path .\results\mountaincar_multi_seed_summary.json
```

This script saves:
- an aggregate reward curve with mean and standard deviation
- a JSON summary with final-window performance metrics

## 📊 Results & Performance

| Environment      | Episodes | Final Performance | Notes |
|-----------------|----------|------------------|------|
| CartPole-v1     | 700      | 500.00 (Solved)  | Stable convergence |
| MountainCar-v0  | 1000     | ~ -130 best      | Significant improvement over baseline (-200) |

### CartPole
![CartPole Reward Curve](results/cartpole_long.png)

### MountainCar
![MountainCar Reward Curve](results/mountaincar_long.png)

## GitHub Notes
- The repository includes a `.gitignore` that excludes the virtual environment, Python cache files, generated videos, and temporary experiment artifacts.
- The main long-run result plots are kept under `results/` so they render correctly on GitHub.
- If you want to regenerate videos locally, run training with `--record-video`; the generated files will be written to `videos/` and ignored by Git.

## Notes
- `CartPole-v1` has unbounded velocity terms in the Gymnasium observation space, so this project uses finite clipping ranges for normalization before the Fourier transform.
- `MountainCar-v0` is much more sensitive to exploration and optimization settings.
- The code is intentionally modular so the same basis, actor, and critic can be reused in other control tasks.

## References
- [Gymnasium CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/)
- [Gymnasium MountainCar-v0](https://gymnasium.farama.org/environments/classic_control/mountain_car/)

