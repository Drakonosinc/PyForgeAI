from __future__ import annotations

import numpy as np
import torch

from ..Interfaces.IAIModel import IAIModel
from ..Models.Model_Builder import get_weights_np, set_weights_np
from ..Serialization.Model_Serializer import load_model, save_model

_GPU_PARAM_THRESHOLD = 65_536


def resolve_torch_device(model: torch.nn.Module, device: str | torch.device | None = None) -> torch.device:
    """Choose CPU automatically for small MLPs where GPU transfer overhead dominates, unless explicitly overridden."""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        total_params = sum(p.numel() for p in model.parameters())
        if total_params >= _GPU_PARAM_THRESHOLD:
            return torch.device("cuda")
    return torch.device("cpu")


class PyTorchAdapter(IAIModel):
    """Adapter wrapping a PyTorch nn.Module under the unified IAIModel interface."""

    def __init__(self, model: torch.nn.Module, device: str | torch.device | None = None) -> None:
        self.model = model
        self.device = resolve_torch_device(model, device=device)
        self.model.to(self.device)

    def predict(self, state: np.ndarray | list[float]) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            state_arr = np.asarray(state, dtype=np.float32)
            state_tensor = torch.as_tensor(state_arr, dtype=torch.float32, device=self.device)
            output = self.model(state_tensor)
            return output.detach().cpu().numpy().flatten()

    def save(self, path: str) -> None:
        save_model(self.model, path, allow_custom=True)

    def load(self, path: str) -> None:
        load_model(path, model=self.model)
        self.model.to(self.device)

    def get_internal_model(self) -> torch.nn.Module:
        return self.model

    def get_weights(self) -> list[np.ndarray]:
        return get_weights_np(self.model)

    def set_weights(self, weights: list[np.ndarray]) -> None:
        set_weights_np(self.model, weights)
