"""One smooth Gaussian translation, with an invertible pullback for the skin.

Material selection/compositing belongs to the anatomical scene. There are no
heart-distance barriers or per-rib velocity holes in this displacement field.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GaussianChest:
    center_mm: np.ndarray
    translation_mm: np.ndarray
    sigma_mm: float = 150.0

    def __post_init__(self):
        center = np.asarray(self.center_mm, dtype=float)
        delta = np.asarray(self.translation_mm, dtype=float)
        if center.shape != (3,) or delta.shape != (3,) or not np.isfinite([center, delta]).all():
            raise ValueError("Finite three-dimensional center and translation required")
        if not np.isfinite(self.sigma_mm) or self.sigma_mm <= 0:
            raise ValueError("A finite positive Gaussian sigma is required")
        amplitude = np.linalg.norm(delta)
        if amplitude > 30.0 + 1e-10:
            raise ValueError("Chest displacement exceeds the authorized 30 mm")
        if amplitude / (self.sigma_mm * np.sqrt(np.e)) >= 0.8:
            raise ValueError("Gaussian gradient is too large for a safely invertible field")
        object.__setattr__(self, "center_mm", center)
        object.__setattr__(self, "translation_mm", delta)

    def weight(self, points):
        relative = np.asarray(points) - self.center_mm
        return np.exp(-np.sum(relative * relative, axis=-1) / (2 * self.sigma_mm**2))

    def forward(self, points):
        points = np.asarray(points, dtype=float)
        return points + self.weight(points)[..., None] * self.translation_mm

    def inverse(self, points):
        points = np.asarray(points, dtype=float)
        result = points.copy()
        for _ in range(128):
            updated = points - self.weight(result)[..., None] * self.translation_mm
            if np.max(np.abs(updated - result), initial=0.0) < 1e-9:
                return updated
            result = updated
        raise RuntimeError("Gaussian inverse did not converge")

    def jacobian(self, points):
        relative = np.asarray(points) - self.center_mm
        gradient = -self.weight(points)[..., None] * relative / self.sigma_mm**2
        return np.eye(3) + self.translation_mm[:, None] * gradient[..., None, :]

    def metadata(self):
        amplitude = float(np.linalg.norm(self.translation_mm))
        return {
            "kind": "analytic_gaussian_translation",
            "center_mm": self.center_mm.tolist(),
            "translation_mm": self.translation_mm.tolist(),
            "amplitude_mm": amplitude,
            "sigma_mm": self.sigma_mm,
            "equation": "F(x)=x+translation*exp(-|x-center|^2/(2*sigma^2))",
            "global_jacobian_determinant_lower_bound": 1
            - amplitude / (self.sigma_mm * np.sqrt(np.e)),
            "skin": "Body and exterior air use the same inverse map; no forward-splat holes.",
        }
