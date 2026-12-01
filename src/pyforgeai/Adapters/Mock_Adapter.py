from __future__ import annotations

import numpy as np

from ..Interfaces.IAIModel import IAIModel


class MockAdapter(IAIModel):
    """Explicit opt-in mock model adapter for testing game loops and UI without neural network overhead."""

    def __init__(
        self,
        output_size: int = 2,
        fixed_output: np.ndarray | list[float] | None = None,
        seed: int | None = None,
    ) -> None:
        if int(output_size) <= 0:
            raise ValueError("output_size must be a positive integer.")
        self.output_size = int(output_size)
        self.fixed_output = (
            np.asarray(fixed_output, dtype=np.float32).flatten() if fixed_output is not None else None
        )
        self._rng = np.random.default_rng(seed)
        self.saved_paths: list[str] = []
        self.loaded_paths: list[str] = []

    def predict(self, state: np.ndarray | list[float]) -> np.ndarray:
        if self.fixed_output is not None:
            return self.fixed_output.copy()
        return self._rng.uniform(-1.0, 1.0, self.output_size).astype(np.float32)

    def save(self, path: str) -> None:
        self.saved_paths.append(path)

    def load(self, path: str) -> None:
        self.loaded_paths.append(path)

    def get_internal_model(self) -> None:
        return None
