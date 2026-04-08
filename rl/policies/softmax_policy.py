"""Softmax policy for discrete-action actor-critic agents."""

from __future__ import annotations

from typing import Final

import numpy as np


class SoftmaxPolicy:
    """Parameterized softmax policy over a discrete action space."""

    def __init__(
        self,
        num_actions: int,
        num_features: int,
        temperature: float = 1.0,
    ) -> None:
        """Initialize a softmax policy with zero parameters.

        Args:
            num_actions: Number of discrete actions.
            num_features: Number of input features.
            temperature: Softmax temperature controlling exploration.

        Raises:
            ValueError: If either dimension is not positive.
        """
        if num_actions <= 0:
            raise ValueError("num_actions must be positive.")
        if num_features <= 0:
            raise ValueError("num_features must be positive.")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive.")

        self.num_actions: Final[int] = num_actions
        self.num_features: Final[int] = num_features
        self.temperature: float = float(temperature)
        self.theta = np.zeros((num_actions, num_features), dtype=np.float64)

    def action_probs(self, phi: np.ndarray) -> np.ndarray:
        """Compute the action distribution for a feature vector."""
        phi_array = np.asarray(phi, dtype=np.float64)
        if phi_array.shape != (self.num_features,):
            raise ValueError(f"phi must have shape ({self.num_features},).")

        logits = (self.theta @ phi_array) / self.temperature
        shifted_logits = logits - np.max(logits)
        exp_logits = np.exp(shifted_logits)
        return exp_logits / np.sum(exp_logits)

    def sample_action(self, phi: np.ndarray) -> int:
        """Sample an action from the current policy."""
        probs = self.action_probs(phi)
        return int(np.random.choice(self.num_actions, p=probs))

    def greedy_action(self, phi: np.ndarray) -> int:
        """Select the highest-probability action without exploration."""
        probs = self.action_probs(phi)
        return int(np.argmax(probs))

    def grad_log_pi(self, phi: np.ndarray, action: int) -> np.ndarray:
        """Compute the gradient of log pi(action | state)."""
        if not 0 <= action < self.num_actions:
            raise ValueError(
                f"action must be in [0, {self.num_actions - 1}], got {action}."
            )

        phi_array = np.asarray(phi, dtype=np.float64)
        if phi_array.shape != (self.num_features,):
            raise ValueError(f"phi must have shape ({self.num_features},).")

        probs = self.action_probs(phi_array)
        one_hot = np.zeros(self.num_actions, dtype=np.float64)
        one_hot[action] = 1.0
        return ((one_hot - probs)[:, np.newaxis] * phi_array[np.newaxis, :]) / self.temperature


if __name__ == "__main__":
    np.random.seed(0)

    policy = SoftmaxPolicy(num_actions=2, num_features=16, temperature=2.0)
    phi = np.linspace(-1.0, 1.0, num=16, dtype=np.float64)

    probs = policy.action_probs(phi)
    sampled_action = policy.sample_action(phi)
    greedy_action = policy.greedy_action(phi)
    grad = policy.grad_log_pi(phi, action=sampled_action)

    print("Action probabilities:", probs)
    print("Sampled action:", sampled_action)
    print("Greedy action:", greedy_action)
    print("Gradient shape:", grad.shape)
