"""Run multi-seed training experiments and summarize aggregate results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_actor_critic import load_env_configs, train

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    """Parse multi-seed experiment arguments."""
    parser = argparse.ArgumentParser(
        description="Run multiple training seeds and aggregate reward curves."
    )
    parser.add_argument("--env", default="MountainCar-v0", help="Gymnasium environment ID.")
    parser.add_argument("--episodes", type=int, default=None, help="Training episodes per seed.")
    parser.add_argument("--order", type=int, default=3, help="Fourier basis order.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2],
        help="List of random seeds to evaluate.",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=PROJECT_ROOT / "configs" / "actor_critic_configs.json",
        help="Path to the JSON config file containing environment hyperparameters.",
    )
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=Path("results/multi_seed_reward_curve.png"),
        help="Path to save the aggregate reward plot.",
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=Path("results/multi_seed_summary.json"),
        help="Path to save the aggregate metrics.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the requested multi-seed experiment."""
    args = parse_args()
    env_configs = load_env_configs(args.config_path)
    if args.env not in env_configs:
        raise ValueError(f"Unsupported env_id: {args.env}")

    config = env_configs[args.env]
    episodes = args.episodes or int(config["episodes"])
    all_rewards: list[np.ndarray] = []

    for seed in args.seeds:
        np.random.seed(seed)
        _, rewards, _ = train(
            env_id=args.env,
            episodes=episodes,
            order=args.order,
            seed=seed,
            env_configs=env_configs,
        )
        all_rewards.append(np.asarray(rewards, dtype=np.float64))

    reward_matrix = np.stack(all_rewards, axis=0)
    mean_rewards = reward_matrix.mean(axis=0)
    std_rewards = reward_matrix.std(axis=0)
    final_window = reward_matrix[:, -50:] if episodes >= 50 else reward_matrix

    args.plot_path.parent.mkdir(parents=True, exist_ok=True)
    args.summary_path.parent.mkdir(parents=True, exist_ok=True)

    x = np.arange(1, episodes + 1, dtype=np.int32)
    plt.figure(figsize=(10, 5))
    plt.plot(x, mean_rewards, label="Mean reward", linewidth=2)
    plt.fill_between(
        x,
        mean_rewards - std_rewards,
        mean_rewards + std_rewards,
        alpha=0.25,
        label="+/- 1 std",
    )
    plt.title(f"Multi-seed Actor-Critic on {args.env}")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.plot_path, dpi=150)
    plt.close()

    summary = {
        "env": args.env,
        "episodes": episodes,
        "seeds": args.seeds,
        "mean_final_50_reward": float(np.mean(final_window)),
        "std_final_50_reward": float(np.std(final_window)),
        "best_mean_reward": float(np.max(mean_rewards)),
    }
    with args.summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(f"Finished multi-seed experiment for {args.env}.")
    print(f"Mean final reward over last window: {summary['mean_final_50_reward']:.2f}")
    print(f"Aggregate plot saved to: {args.plot_path.resolve()}")
    print(f"Summary saved to: {args.summary_path.resolve()}")


if __name__ == "__main__":
    main()
