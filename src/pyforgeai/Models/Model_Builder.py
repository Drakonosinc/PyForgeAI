from __future__ import annotations

import os
from typing import Any, Sequence
import numpy as np

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


def load_tensorflow(optional: bool = True) -> Any:
    """Lazily import TensorFlow, configuring env vars only when TensorFlow is actually requested."""
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import tensorflow as tf
        return tf
    except ImportError:
        if optional:
            return None
        raise ImportError(
            "TensorFlow is not installed. Install it with `pip install pyforgeai-engine[tensorflow]`."
        )


def is_torch_model(model: Any) -> bool:
    return torch is not None and isinstance(model, torch.nn.Module)


def is_tf_model(model: Any) -> bool:
    if hasattr(model, "_keras_model") and hasattr(model, "trainable_variables"):
        return True
    if not hasattr(model, "trainable_variables"):
        return False
    tf = load_tensorflow(optional=True)
    return (tf is not None) and isinstance(model, tf.keras.Model)


def is_pyforge_model(model: Any) -> bool:
    """Return True if `model` (or its unwrapped inner model) is a PyForgeAI SimpleNN model."""
    inner = model.get_internal_model() if hasattr(model, "get_internal_model") else model
    return bool(inner is not None and getattr(inner, "_is_pyforge_model", False))


def ensure_built_if_tf(model: Any, input_size: int) -> None:
    if is_tf_model(model):
        if not getattr(model, "built", False) or len(model.weights) == 0:
            tf = load_tensorflow(optional=False)
            dummy = tf.zeros((1, int(input_size)), dtype=tf.float32)
            _ = model(dummy, training=False)


def normalize_backend_name(type_model: str) -> str:
    norm = str(type_model).strip().capitalize()
    if norm in ("Pytorch", "Torch"):
        return "Pytorch"
    if norm in ("Tensorflow", "Tf", "Keras"):
        return "Tensorflow"
    raise ValueError(f"Unknown backend '{type_model}'. Supported backends: 'Pytorch', 'Tensorflow'.")


def build_model(
    type_model: str,
    input_size: int,
    output_size: int,
    hidden_sizes: Sequence[int] | None = None,
    activation: str = "relu",
    record_activations: bool = True,
    output_activation: str | None = None,
    seed: int | None = None,
) -> Any:
    """Instantiate a neural network for the requested backend ('Pytorch' or 'Tensorflow')."""
    backend = normalize_backend_name(type_model)
    if backend == "Pytorch":
        if torch is None:
            raise ImportError("PyTorch is not installed in the current environment.")
        from .Neural_Network_Pytorch import SimpleNN_Pytorch

        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                return SimpleNN_Pytorch(
                    input_size=input_size,
                    output_size=output_size,
                    hidden_sizes=hidden_sizes,
                    activation=activation,
                    record_activations=record_activations,
                    output_activation=output_activation,
                )
        return SimpleNN_Pytorch(
            input_size=input_size,
            output_size=output_size,
            hidden_sizes=hidden_sizes,
            activation=activation,
            record_activations=record_activations,
            output_activation=output_activation,
        )

    tf = load_tensorflow(optional=False)
    from .Neural_Network_Tensorflow import SimpleNN_Tensorflow

    if seed is not None:
        tf.keras.utils.set_random_seed(int(seed))
    model = SimpleNN_Tensorflow(
        input_size=input_size,
        output_size=output_size,
        hidden_sizes=hidden_sizes,
        activation=activation,
        record_activations=record_activations,
        output_activation=output_activation,
    )
    ensure_built_if_tf(model, input_size)
    return model


def get_weights_np(model: Any) -> list[np.ndarray]:
    """Extract all parameters from a PyTorch or TensorFlow model as a list of NumPy float32 arrays."""
    if hasattr(model, "get_internal_model"):
        model = model.get_internal_model()
    if is_torch_model(model):
        return [p.detach().cpu().numpy().astype(np.float32, copy=True) for p in model.parameters()]
    if is_tf_model(model):
        return [np.asarray(w, dtype=np.float32).copy() for w in model.get_weights()]
    raise TypeError(f"Unsupported model type for weight extraction: {type(model).__name__}")


def set_weights_np(model: Any, weights: Sequence[np.ndarray]) -> None:
    """Strictly copy a sequence of NumPy weight arrays into a PyTorch or TensorFlow model in-place."""
    if hasattr(model, "get_internal_model"):
        model = model.get_internal_model()
    if is_torch_model(model):
        params = list(model.parameters())
        if len(weights) != len(params):
            raise ValueError(
                f"Expected {len(params)} weight arrays for PyTorch model, got {len(weights)}."
            )
        with torch.no_grad():
            for idx, (p, w) in enumerate(zip(params, weights)):
                arr = np.asarray(w, dtype=np.float32)
                expected_shape = tuple(p.shape)
                if arr.shape != expected_shape:
                    raise ValueError(
                        f"Weight shape mismatch at index {idx}: expected {expected_shape}, got {arr.shape}."
                    )
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"Weight array at index {idx} contains non-finite values (NaN or Inf).")
                tensor_w = torch.from_numpy(arr.copy()).to(p.device, dtype=p.dtype)
                p.copy_(tensor_w)
        return
    if is_tf_model(model):
        expected = model.weights
        if len(weights) != len(expected):
            raise ValueError(
                f"Expected {len(expected)} weight arrays for TensorFlow model, got {len(weights)}."
            )
        converted: list[np.ndarray] = []
        for idx, (target_var, w) in enumerate(zip(expected, weights)):
            arr = np.asarray(w, dtype=np.float32)
            expected_shape = tuple(int(d) for d in target_var.shape)
            if arr.shape != expected_shape:
                raise ValueError(
                    f"Weight shape mismatch at index {idx}: expected {expected_shape}, got {arr.shape}."
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Weight array at index {idx} contains non-finite values (NaN or Inf).")
            converted.append(arr)
        model.set_weights(converted)
        return
    raise TypeError(f"Unsupported model type for weight assignment: {type(model).__name__}")


def to_canonical_weights(model: Any) -> list[np.ndarray]:
    """Return weights in backend-neutral canonical layout: 2D kernels as (out_features, in_features)."""
    if hasattr(model, "get_internal_model"):
        model = model.get_internal_model()
    raw = get_weights_np(model)
    if is_torch_model(model):
        return raw
    if is_tf_model(model):
        return [w.T.copy() if w.ndim == 2 else w.copy() for w in raw]
    raise TypeError(f"Unsupported model type: {type(model).__name__}")


def from_canonical_weights(weights: Sequence[np.ndarray], target_backend: str) -> list[np.ndarray]:
    """Convert canonical weight arrays into the native layout expected by `target_backend`."""
    backend = normalize_backend_name(target_backend)
    if backend == "Pytorch":
        return [np.asarray(w, dtype=np.float32).copy() for w in weights]
    return [
        np.asarray(w, dtype=np.float32).T.copy() if np.asarray(w).ndim == 2 else np.asarray(w, dtype=np.float32).copy()
        for w in weights
    ]


def infer_architecture(model: Any) -> tuple[str, int, int, list[int]]:
    """Infer (type_model, input_size, output_size, hidden_sizes) from a PyForgeAI model instance."""
    if hasattr(model, "get_internal_model"):
        model = model.get_internal_model()
    if is_torch_model(model):
        type_model = "Pytorch"
    elif is_tf_model(model):
        type_model = "Tensorflow"
    else:
        raise TypeError(f"Unsupported model type for architecture inference: {type(model).__name__}")

    input_size = getattr(model, "input_size", None)
    output_size = getattr(model, "output_size", None)
    hidden_sizes = getattr(model, "hidden_sizes", None)

    if isinstance(input_size, int) and isinstance(output_size, int) and hidden_sizes is not None:
        return type_model, int(input_size), int(output_size), [int(h) for h in hidden_sizes]

    if is_torch_model(model) and hasattr(model, "hidden_layers") and hasattr(model, "output_layer"):
        h_layers = list(model.hidden_layers)
        in_sz = int(h_layers[0].in_features) if h_layers else int(model.output_layer.in_features)
        out_sz = int(model.output_layer.out_features)
        h_sizes = [int(layer.out_features) for layer in h_layers]
        return type_model, in_sz, out_sz, h_sizes

    raise ValueError(
        f"Cannot infer MLP architecture from custom model '{type(model).__name__}'. "
        "Pass an instantiated model explicitly when saving or loading custom architectures."
    )


def clone_model(
    model: Any,
    type_model: str | None = None,
    input_size: int | None = None,
    output_size: int | None = None,
    hidden_sizes: Sequence[int] | None = None,
) -> Any:
    """Create a deep copy of a model preserving architecture, activations, and weights (including cross-backend)."""
    inner = model.get_internal_model() if hasattr(model, "get_internal_model") else model
    inferred_type, inferred_in, inferred_out, inferred_hidden = infer_architecture(inner)
    target_type = normalize_backend_name(type_model) if type_model is not None else inferred_type
    target_in = int(input_size) if input_size is not None else inferred_in
    target_out = int(output_size) if output_size is not None else inferred_out
    target_hidden = [int(h) for h in hidden_sizes] if hidden_sizes is not None else inferred_hidden
    record_act = bool(getattr(inner, "record_activations", True))
    activation = str(getattr(inner, "activation_name", "relu"))
    output_activation = getattr(inner, "output_activation_name", None)

    cloned = build_model(
        target_type,
        target_in,
        target_out,
        hidden_sizes=target_hidden,
        activation=activation,
        record_activations=record_act,
        output_activation=output_activation,
    )
    canonical = to_canonical_weights(inner)
    set_weights_np(cloned, from_canonical_weights(canonical, target_type))
    return cloned
