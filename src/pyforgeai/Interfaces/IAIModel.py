from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
import numpy as np


class IAIModel(ABC):
    """Unified contract for AI model adapters across backends (PyTorch, TensorFlow, Mock)."""

    @abstractmethod
    def predict(self, state: np.ndarray | list[float]) -> np.ndarray:
        """Run a forward pass on a 1D or 2D state array and return raw output logits/values."""
        pass

    def _single_output_probability(self, raw_value: float) -> float:
        inner = self.get_internal_model()
        out_act = getattr(inner, "output_activation_name", None) if inner is not None else None
        if out_act == "sigmoid":
            return float(np.clip(raw_value, 0.0, 1.0))
        if out_act == "tanh":
            return float(np.clip((raw_value + 1.0) * 0.5, 0.0, 1.0))
        clipped = float(np.clip(raw_value, -60.0, 60.0))
        return float(1.0 / (1.0 + np.exp(-clipped)))

    def _single_output_threshold(self, threshold: float | None) -> float:
        if threshold is not None:
            return float(threshold)
        inner = self.get_internal_model()
        out_act = getattr(inner, "output_activation_name", None) if inner is not None else None
        return 0.5 if out_act == "sigmoid" else 0.0

    def predict_probabilities(self, state: np.ndarray | list[float]) -> np.ndarray:
        """Return normalized action probabilities from raw model predictions.

        For single-neuron outputs (`len(logits) == 1`), returns `[1 - p, p]`.
        For multi-neuron outputs, returns softmax probabilities.
        """
        logits = np.asarray(self.predict(state), dtype=np.float32).flatten()
        if logits.size == 0:
            raise ValueError("Model returned an empty output tensor.")
        if logits.size == 1:
            p = self._single_output_probability(float(logits[0]))
            return np.array([1.0 - p, p], dtype=np.float32)

        shifted = logits - np.max(logits)
        exp_scores = np.exp(shifted)
        total = np.sum(exp_scores)
        if total == 0.0 or not np.isfinite(total):
            return np.full_like(logits, 1.0 / logits.size)
        return (exp_scores / total).astype(np.float32)

    def predict_action(
        self,
        state: np.ndarray | list[float],
        deterministic: bool = True,
        action_mode: str = "discrete",
        threshold: float | None = None,
        action_bounds: tuple[float, float] | None = None,
    ) -> int | list[int] | np.ndarray:
        """Select discrete, multi-binary, or continuous actions from the model output."""
        raw = np.asarray(self.predict(state), dtype=np.float32).flatten()
        if raw.size == 0:
            raise ValueError("Model returned an empty output tensor.")

        mode = str(action_mode).strip().lower()
        if mode == "discrete":
            if raw.size == 1:
                if deterministic:
                    thr = self._single_output_threshold(threshold)
                    return 1 if float(raw[0]) > thr else 0
                probs = self.predict_probabilities(state)
                return int(np.random.choice(2, p=probs))
            if deterministic:
                return int(np.argmax(raw))
            probs = self.predict_probabilities(state)
            return int(np.random.choice(len(probs), p=probs))

        if mode == "multi_binary":
            if deterministic:
                thr = self._single_output_threshold(threshold)
                return [1 if float(v) > thr else 0 for v in raw]
            return [1 if np.random.random() < self._single_output_probability(float(v)) else 0 for v in raw]

        if mode == "continuous":
            if action_bounds is not None:
                low, high = float(action_bounds[0]), float(action_bounds[1])
                inner = self.get_internal_model()
                out_act = getattr(inner, "output_activation_name", None) if inner is not None else None
                if out_act == "tanh":
                    scaled = low + ((np.clip(raw, -1.0, 1.0) + 1.0) * 0.5) * (high - low)
                    return scaled.astype(np.float32)
                if out_act == "sigmoid":
                    scaled = low + np.clip(raw, 0.0, 1.0) * (high - low)
                    return scaled.astype(np.float32)
                return np.clip(raw, low, high).astype(np.float32)
            return raw.astype(np.float32)

        raise ValueError(
            f"Unsupported action_mode '{action_mode}'. Choose from 'discrete', 'multi_binary', or 'continuous'."
        )

    @abstractmethod
    def save(self, path: str) -> None:
        """Persist model weights/state to disk."""
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """Restore model weights/state from disk."""
        pass

    @abstractmethod
    def get_internal_model(self) -> Any:
        """Return the underlying framework model (e.g., torch.nn.Module or SimpleNN_Tensorflow)."""
        pass

    def get_weights(self) -> list[np.ndarray]:
        """Extract all trainable parameter tensors as a list of detached NumPy arrays."""
        raise NotImplementedError("Weight extraction is not implemented for this adapter.")

    def set_weights(self, weights: list[np.ndarray]) -> None:
        """Inject a list of NumPy parameter arrays into the underlying model."""
        raise NotImplementedError("Weight assignment is not implemented for this adapter.")

    def get_activations(self) -> np.ndarray | None:
        """Return normalized hidden-layer activations (shape: [1, N] in [0, 1]) for UI visualization."""
        model = self.get_internal_model()
        return getattr(model, "activations", None) if model is not None else None
