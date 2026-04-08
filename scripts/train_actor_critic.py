"""Training script for the Fourier-basis Actor-Critic agent."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Any

import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import matplotlib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl.agents.actor_critic_agent import ActorCriticAgent
from rl.features.fourier_basis import FourierBasis
from rl.policies.softmax_policy import SoftmaxPolicy
from rl.value_functions.value_function import ValueFunction

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "actor_critic_configs.json"


def load_env_configs(config_path: Path) -> dict[str, dict[str, Any]]:
    """Load environment hyperparameters from a JSON config file."""
    with config_path.open("r", encoding="utf-8") as file:
        raw_configs = json.load(file)

    env_configs: dict[str, dict[str, Any]] = {}
    for env_id, config in raw_configs.items():
        env_configs[env_id] = {
            **config,
            "low": np.asarray(config["low"], dtype=np.float64),
            "high": np.asarray(config["high"], dtype=np.float64),
        }
    return env_configs


def moving_average(values: list[float], window: int) -> np.ndarray:
    """Compute a simple moving average for plotting."""
    if not values:
        return np.array([], dtype=np.float64)

    window = max(1, min(window, len(values)))
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(np.asarray(values, dtype=np.float64), kernel, mode="valid")


def build_agent(
    env_id: str,
    order: int,
    env_configs: dict[str, dict[str, Any]],
) -> ActorCriticAgent:
    """Build an Actor-Critic agent for a supported Gymnasium environment."""
    if env_id not in env_configs:
        raise ValueError(f"Unsupported env_id: {env_id}")

    config = env_configs[env_id]
    env = gym.make(env_id)
    try:
        state_dim = int(env.observation_space.shape[0])
        num_actions = int(env.action_space.n)
    finally:
        env.close()

    basis = FourierBasis(
        state_dim=state_dim,
        order=order,
        low=config["low"],
        high=config["high"],
    )
    policy = SoftmaxPolicy(
        num_actions=num_actions,
        num_features=basis.num_features,
        temperature=float(config.get("temperature", 1.0)),
    )
    value_fn = ValueFunction(num_features=basis.num_features)

    return ActorCriticAgent(
        basis=basis,
        policy=policy,
        value_fn=value_fn,
        gamma=config["gamma"],
        lambda_actor=config["lambda_actor"],
        lambda_critic=config["lambda_critic"],
        alpha_actor=config["alpha_actor"],
        alpha_critic=config["alpha_critic"],
    )


def update_policy_temperature(
    agent: ActorCriticAgent,
    config: dict[str, Any],
    episode: int,
    episodes: int,
) -> None:
    """Optionally anneal the policy temperature during training."""
    start = float(config.get("temperature", 1.0))
    end = float(config.get("temperature_end", start))
    anneal_episodes = int(config.get("temperature_anneal_episodes", episodes))

    if anneal_episodes <= 1 or np.isclose(start, end):
        agent.policy.temperature = start
        return

    progress = min(max((episode - 1) / (anneal_episodes - 1), 0.0), 1.0)
    agent.policy.temperature = start + progress * (end - start)


def train(
    env_id: str,
    episodes: int,
    order: int,
    seed: int,
    env_configs: dict[str, dict[str, Any]],
    render: bool = False,
) -> tuple[ActorCriticAgent, list[float], float]:
    """Train the Actor-Critic agent online for multiple episodes."""
    render_mode = "human" if render else None
    env = gym.make(env_id, render_mode=render_mode)
    agent = build_agent(env_id=env_id, order=order, env_configs=env_configs)
    config = env_configs[env_id]
    rewards: list[float] = []
    best_reward = float("-inf")
    best_theta = deepcopy(agent.policy.theta)
    best_w = deepcopy(agent.value_fn.w)

    try:
        for episode in range(1, episodes + 1):
            update_policy_temperature(agent, config, episode, episodes)
            state, _ = env.reset(seed=seed + episode - 1)
            agent.reset_traces()
            done = False
            episode_reward = 0.0

            while not done:
                action = agent.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                agent.update(
                    state=state,
                    action=action,
                    reward=float(reward),
                    next_state=next_state,
                    done=done,
                )

                state = next_state
                episode_reward += float(reward)

            rewards.append(episode_reward)
            if episode_reward > best_reward:
                best_reward = float(episode_reward)
                best_theta = deepcopy(agent.policy.theta)
                best_w = deepcopy(agent.value_fn.w)

            if episode % 50 == 0:
                avg_reward = float(np.mean(rewards[-50:]))
                print(
                    f"Episode {episode:4d}/{episodes} | "
                    f"average reward (last 50): {avg_reward:.2f} | "
                    f"temperature: {agent.policy.temperature:.3f}"
                )
    finally:
        env.close()

    agent.policy.theta = deepcopy(best_theta)
    agent.value_fn.w = deepcopy(best_w)
    print(f"Best episode reward achieved: {best_reward:.2f}")
    return agent, rewards, best_reward


def evaluate_episode(
    agent: ActorCriticAgent,
    env_id: str,
    seed: int,
) -> float:
    """Run one greedy evaluation episode without recording."""
    env = gym.make(env_id)
    try:
        state, _ = env.reset(seed=seed)
        done = False
        total_reward = 0.0
        while not done:
            action = agent.select_greedy_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = next_state
            total_reward += float(reward)
    finally:
        env.close()
    return total_reward


def record_evaluation_video(
    agent: ActorCriticAgent,
    env_id: str,
    seed: int,
    video_dir: Path,
) -> float:
    """Record one greedy evaluation episode using Gymnasium RecordVideo."""
    video_dir.mkdir(parents=True, exist_ok=True)
    env = gym.make(env_id, render_mode="rgb_array")
    wrapped_env = RecordVideo(
        env,
        video_folder=str(video_dir),
        episode_trigger=lambda episode_id: episode_id == 0,
        name_prefix=env_id.replace("/", "_").replace("-", "_").lower(),
        disable_logger=True,
    )

    try:
        state, _ = wrapped_env.reset(seed=seed)
        done = False
        total_reward = 0.0
        while not done:
            action = agent.select_greedy_action(state)
            next_state, reward, terminated, truncated, _ = wrapped_env.step(action)
            done = terminated or truncated
            state = next_state
            total_reward += float(reward)
    finally:
        wrapped_env.close()

    return total_reward


def plot_rewards(rewards: list[float], env_id: str, output_path: Path) -> None:
    """Plot the reward curve and a moving average, then save to disk."""
    episodes = np.arange(1, len(rewards) + 1, dtype=np.int32)
    ma_window = min(50, len(rewards))
    smoothed = moving_average(rewards, ma_window)
    smoothed_x = np.arange(ma_window, len(rewards) + 1, dtype=np.int32)

    plt.figure(figsize=(10, 5))
    plt.plot(episodes, rewards, label="Episode reward", alpha=0.45)
    if smoothed.size > 0:
        plt.plot(smoothed_x, smoothed, label=f"{ma_window}-episode average", linewidth=2)
    plt.title(f"Actor-Critic Training on {env_id}")
    plt.xlabel("Episode")
    plt.ylabel("Total reward")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train a Fourier-basis Actor-Critic agent on Gymnasium classic control tasks."
    )
    parser.add_argument("--env", default="CartPole-v1", help="Gymnasium environment to train on.")
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Number of training episodes. Defaults depend on the environment.",
    )
    parser.add_argument("--order", type=int, default=3, help="Fourier basis order.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for training.")
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=Path("results/reward_curve.png"),
        help="Path to save the reward plot.",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the JSON config file containing environment hyperparameters.",
    )
    parser.add_argument(
        "--record-video",
        action="store_true",
        help="Record one greedy evaluation episode after training.",
    )
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=Path("videos"),
        help="Directory where evaluation videos will be saved.",
    )
    parser.add_argument("--render", action="store_true", help="Render the environment during training.")
    return parser.parse_args()


def main() -> None:
    """Run training, optionally record an evaluation video, and save a reward plot."""
    args = parse_args()
    env_configs = load_env_configs(args.config_path)
    if args.env not in env_configs:
        raise ValueError(f"Unsupported env_id: {args.env}")

    config = env_configs[args.env]
    episodes = args.episodes or int(config["episodes"])

    np.random.seed(args.seed)
    agent, rewards, best_reward = train(
        env_id=args.env,
        episodes=episodes,
        order=args.order,
        seed=args.seed,
        env_configs=env_configs,
        render=args.render,
    )

    plot_rewards(rewards, env_id=args.env, output_path=args.plot_path)
    final_window = rewards[-50:] if len(rewards) >= 50 else rewards
    print(f"Training finished for {args.env}.")
    print(f"Final reward average over last window: {np.mean(final_window):.2f}")
    print(f"Best reward restored into agent: {best_reward:.2f}")
    print(f"Reward plot saved to: {args.plot_path.resolve()}")

    eval_reward = evaluate_episode(agent, env_id=args.env, seed=args.seed + 10_000)
    print(f"Greedy evaluation reward with restored best policy: {eval_reward:.2f}")

    if args.record_video:
        video_reward = record_evaluation_video(
            agent,
            env_id=args.env,
            seed=args.seed + 20_000,
            video_dir=args.video_dir,
        )
        print(f"Recorded greedy evaluation reward: {video_reward:.2f}")
        print(f"Evaluation video saved under: {args.video_dir.resolve()}")


if __name__ == "__main__":
    main()
