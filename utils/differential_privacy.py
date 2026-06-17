import numpy as np
from typing import Union

class DifferentialPrivacy:
    def __init__(self, epsilon: float = 1.0, delta: float = 1e-5, sensitivity: float = 1.0):
        if epsilon <= 0:
            raise ValueError("Epsilon must be positive.")
        self.epsilon = epsilon
        self.delta = delta
        self.sensitivity = sensitivity

    # Laplace Mechanism (Pure ε-DP)
    def apply_laplace(self, value: Union[np.ndarray, float]) -> np.ndarray:
        value = np.asarray(value, dtype=float)
        scale = self.sensitivity / self.epsilon
        noise = np.random.laplace(0, scale, size=value.shape)
        return value + noise

    # Gaussian Mechanism ((ε, δ)-DP)
    def apply_gaussian(self, value: Union[np.ndarray, float]) -> np.ndarray:
        value = np.asarray(value, dtype=float)
        sigma = self.sensitivity * np.sqrt(2 * np.log(1.25 / self.delta)) / self.epsilon
        noise = np.random.normal(0, sigma, size=value.shape)
        return value + noise

    # Clip and Perturb Gradients (Core of DP-SGD)
    def perturb_gradients(self, gradients: np.ndarray, clip_norm: float = 1.0, mechanism: str = "gaussian"):
        # Clip
        norm = np.linalg.norm(gradients)
        if norm > clip_norm:
            gradients = gradients * (clip_norm / norm)
        
        self.sensitivity = clip_norm
        if mechanism.lower() == "laplace":
            return self.apply_laplace(gradients)
        else:
            return self.apply_gaussian(gradients)

    @staticmethod
    def privacy_loss(epsilon: float) -> str:
        if epsilon < 0.5:
            return "Very High Privacy (Low Utility)"
        elif epsilon < 2.0:
            return "High Privacy"
        elif epsilon < 5.0:
            return "Moderate Privacy"
        else:
            return "Low Privacy (High Utility)"