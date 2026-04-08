"""Fourier basis feature transformation for continuous-state RL tasks."""

from __future__ import annotations

from typing import Final

import numpy as np


class FourierBasis:
    """Map continuous states to Fourier basis features.

    The state is first normalized to the unit interval using the provided
    lower and upper bounds, then transformed as:

        phi(s) = cos(pi * (coeffs @ s_norm))

    where each row of ``coeffs`` is a coefficient vector c in [0, order]^d.
    """

    def __init__(
        self,
        state_dim: int,
        order: int,
        low: np.ndarray,
        high: np.ndarray,
    ) -> None:
        """Initialize a Fourier basis transformer.

        Args:
            state_dim: Number of state dimensions.
            order: Maximum Fourier coefficient per dimension.
            low: Lower bounds for each state dimension.
            high: Upper bounds for each state dimension.

        Raises:
            ValueError: If inputs are inconsistent or invalid.
        """
        if state_dim <= 0:
            raise ValueError("state_dim must be positive.")
        if order < 0:
            raise ValueError("order must be non-negative.")

        self.state_dim: Final[int] = state_dim
        self.order: Final[int] = order
        self.low = np.asarray(low, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)

        if self.low.shape != (state_dim,):
            raise ValueError(f"low must have shape ({state_dim},).")
        if self.high.shape != (state_dim,):
            raise ValueError(f"high must have shape ({state_dim},).")

        scale = self.high - self.low
        if np.any(scale <= 0.0):
            raise ValueError("Each element of high must be greater than low.")

        self._scale = scale
        self.coeffs = self._generate_coeffs()
        self.num_features: Final[int] = self.coeffs.shape[0]

    def _generate_coeffs(self) -> np.ndarray:
        """Generate all coefficient vectors in [0, order]^state_dim."""
        grids = np.meshgrid(
            *([np.arange(self.order + 1, dtype=np.float64)] * self.state_dim),
            indexing="ij",
        )
        return np.stack(grids, axis=-1).reshape(-1, self.state_dim)

    def transform(self, state: np.ndarray) -> np.ndarray:
        """Transform a continuous state into Fourier basis features.

        Args:
            state: State vector with shape ``(state_dim,)``.

        Returns:
            Feature vector with shape ``(num_features,)``.

        Raises:
            ValueError: If the provided state shape is invalid.
        """
        state_array = np.asarray(state, dtype=np.float64)
        if state_array.shape != (self.state_dim,):
            raise ValueError(f"state must have shape ({self.state_dim},).")

        s_norm = np.clip((state_array - self.low) / self._scale, 0.0, 1.0)
        return np.cos(np.pi * (self.coeffs @ s_norm))


if __name__ == "__main__":
    mountain_car_basis = FourierBasis(
        state_dim=2,
        order=3,
        low=np.array([-1.2, -0.07], dtype=np.float64),
        high=np.array([0.6, 0.07], dtype=np.float64),
    )
    sample_state = np.array([-0.5, 0.02], dtype=np.float64)
    features = mountain_car_basis.transform(sample_state)

    print("Feature shape:", features.shape)
    print("First five features:", features[:5])
