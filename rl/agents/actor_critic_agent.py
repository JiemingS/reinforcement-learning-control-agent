"""Actor-Critic agent with eligibility traces for continuous-state tasks."""

from __future__ import annotations

import numpy as np

from rl.features.fourier_basis import FourierBasis
from rl.policies.softmax_policy import SoftmaxPolicy
from rl.value_functions.value_function import ValueFunction


class ActorCriticAgent:
    """Online Actor-Critic agent with separate actor and critic traces."""

    def __init__(
        self,
        basis: FourierBasis,
        policy: SoftmaxPolicy,
        value_fn: ValueFunction,
        gamma: float,
        lambda_actor: float,
        lambda_critic: float,
        alpha_actor: float,
        alpha_critic: float,
        delta_clip: float | None = 10.0,
    ) -> None:
        """Initialize the agent and its eligibility traces."""
        if policy.num_features != basis.num_features:
            raise ValueError("policy.num_features must match basis.num_features.")
        if value_fn.num_features != basis.num_features:
            raise ValueError("value_fn.num_features must match basis.num_features.")

        self.basis = basis
        self.policy = policy
        self.value_fn = value_fn
        self.gamma = float(gamma)
        self.lambda_actor = float(lambda_actor)
        self.lambda_critic = float(lambda_critic)
        self.alpha_actor = float(alpha_actor)
        self.alpha_critic = float(alpha_critic)
        self.delta_clip = None if delta_clip is None else float(delta_clip)

        self.e_theta = np.zeros_like(self.policy.theta, dtype=np.float64)
        self.e_w = np.zeros_like(self.value_fn.w, dtype=np.float64)

    def reset_traces(self) -> None:
        """Reset actor and critic eligibility traces to zero."""
        self.e_theta.fill(0.0)
        self.e_w.fill(0.0)

    def select_action(self, state: np.ndarray) -> int:
        """Transform the state and sample an action from the policy."""
        phi = self.basis.transform(state)
        return self.policy.sample_action(phi)

    def select_greedy_action(self, state: np.ndarray) -> int:
        """Transform the state and choose the greedy action."""
        phi = self.basis.transform(state)
        return self.policy.greedy_action(phi)

    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> float:
        """Perform one online Actor-Critic update step."""
        phi = self.basis.transform(state)
        next_phi = self.basis.transform(next_state)

        v = self.value_fn.predict(phi)
        next_v = 0.0 if done else self.value_fn.predict(next_phi)
        delta = float(reward + self.gamma * next_v - v)
        if self.delta_clip is not None:
            delta = float(np.clip(delta, -self.delta_clip, self.delta_clip))

        self.e_w = self.gamma * self.lambda_critic * self.e_w + phi
        self.value_fn.w += self.alpha_critic * delta * self.e_w

        grad = self.policy.grad_log_pi(phi, action)
        self.e_theta = self.gamma * self.lambda_actor * self.e_theta + grad
        self.policy.theta += self.alpha_actor * delta * self.e_theta

        if done:
            self.reset_traces()

        return delta
