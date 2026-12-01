from __future__ import annotations

from typing import Any

from ..Interfaces.IAIModel import IAIModel
from ..Models.Model_Builder import is_tf_model, is_torch_model
from .Mock_Adapter import MockAdapter
from .PyTorch_Adapter import PyTorchAdapter
from .TensorFlow_Adapter import TensorFlowAdapter


def wrap_model(model: Any) -> IAIModel:
    """Wrap a PyTorch or TensorFlow model into its IAIModel adapter. Raises TypeError for unknown objects."""
    if isinstance(model, IAIModel):
        return model
    if is_torch_model(model):
        return PyTorchAdapter(model)
    if is_tf_model(model):
        return TensorFlowAdapter(model)
    raise TypeError(
        f"Cannot wrap object of type '{type(model).__name__}' as an IAIModel. "
        "Expected a PyTorch nn.Module, TensorFlow/Keras model, or IAIModel adapter. "
        "To use a mock for testing, instantiate MockAdapter(...) explicitly."
    )


__all__ = [
    "MockAdapter",
    "PyTorchAdapter",
    "TensorFlowAdapter",
    "wrap_model",
]
