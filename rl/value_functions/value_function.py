"""Linear value function approximator for actor-critic methods."""

from __future__ import annotations

from typing import Final

import numpy as np


class ValueFunction:
    """Estimate state values from feature vectors with a linear model."""

    def __init__(self, num_features: int) -> None:
        """Initialize the value function with zero weights.

        Args:
            num_features: Number of input features.

        Raises:
            ValueError: If ``num_features`` is not positive.
        """
        if num_features <= 0:
            raise ValueError("num_features must be positive.")

        self.num_features: Final[int] = num_features
        self.w = np.zeros(num_features, dtype=np.float64)

    def predict(self, phi: np.ndarray) -> float:
        """Predict the scalar value for a feature vector.

        Args:
            phi: Feature vector with shape ``(num_features,)``.

        Returns:
            Scalar value estimate ``V(s)``.

        Raises:
            ValueError: If the feature vector shape is invalid.
        """
        phi_array = np.asarray(phi, dtype=np.float64)
        if phi_array.shape != (self.num_features,):
            raise ValueError(f"phi must have shape ({self.num_features},).")

        return float(np.dot(self.w, phi_array))

    def update(self, phi: np.ndarray, delta: float, alpha: float) -> None:
        """Apply a TD-style linear update to the weights.

        Args:
            phi: Feature vector with shape ``(num_features,)``.
            delta: Temporal-difference error.
            alpha: Learning rate.

        Raises:
            ValueError: If the feature vector shape is invalid.
        """
        phi_array = np.asarray(phi, dtype=np.float64)
        if phi_array.shape != (self.num_features,):
            raise ValueError(f"phi must have shape ({self.num_features},).")

        self.w += alpha * delta * phi_array


if __name__ == "__main__":
    value_function = ValueFunction(num_features=4)
    phi = np.array([1.0, 0.5, -0.25, 0.75], dtype=np.float64)

    print("Initial value:", value_function.predict(phi))
    value_function.update(phi, delta=1.2, alpha=0.1)
    print("Updated value:", value_function.predict(phi))
