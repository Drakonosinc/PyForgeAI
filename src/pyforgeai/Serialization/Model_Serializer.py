from __future__ import annotations

import io
import json
import math
import os
import tempfile
import zipfile
from typing import Any, Sequence
import numpy as np

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from ..Models.Model_Builder import (
    build_model,
    from_canonical_weights,
    get_weights_np,
    infer_architecture,
    is_pyforge_model,
    is_tf_model,
    is_torch_model,
    load_tensorflow,
    normalize_backend_name,
    set_weights_np,
    to_canonical_weights,
)

PYFORGE_FORMAT_VERSION = 2


def _validate_path(path: Any) -> str:
    if path is None or not isinstance(path, (str, os.PathLike)):
        raise ValueError(f"Expected a valid file path (str or PathLike), got {type(path).__name__}.")
    path_str = os.fspath(path)
    if not str(path_str).strip():
        raise ValueError("Checkpoint path cannot be empty.")
    return str(path_str)


def _atomic_write_zip(path: str, manifest: dict[str, Any], weights: Sequence[np.ndarray]) -> None:
    abs_path = os.path.abspath(path)
    parent_dir = os.path.dirname(abs_path)
    if parent_dir and not os.path.exists(parent_dir):
        os.makedirs(parent_dir, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(dir=parent_dir or ".", prefix=".pyforge_", suffix=".tmp")
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
            for idx, w in enumerate(weights):
                buf = io.BytesIO()
                np.save(buf, np.asarray(w, dtype=np.float32), allow_pickle=False)
                zf.writestr(f"weights/w_{idx}.npy", buf.getvalue())
        os.replace(tmp_path, abs_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _read_pyforge_zip(path: str) -> tuple[dict[str, Any], list[np.ndarray]]:
    with zipfile.ZipFile(path, mode="r") as zf:
        if "manifest.json" not in zf.namelist():
            raise ValueError(f"Archive '{path}' is not a PyForgeAI v2 checkpoint (missing manifest.json).")
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        num_weights = int(manifest.get("num_weights", 0))
        weights: list[np.ndarray] = []
        for idx in range(num_weights):
            entry = f"weights/w_{idx}.npy"
            if entry not in zf.namelist():
                raise ValueError(f"Corrupted checkpoint '{path}': missing tensor '{entry}'.")
            raw_bytes = zf.read(entry)
            arr = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
            weights.append(np.asarray(arr, dtype=np.float32))
    return manifest, weights


def inspect_checkpoint(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Inspect a saved checkpoint file without constructing a full model."""
    resolved = _validate_path(path)
    if not os.path.exists(resolved):
        raise FileNotFoundError(f"Checkpoint file not found: '{resolved}'")

    if zipfile.is_zipfile(resolved):
        with zipfile.ZipFile(resolved, mode="r") as zf:
            names = zf.namelist()
            if "manifest.json" in names:
                return json.loads(zf.read("manifest.json").decode("utf-8"))
            if any(n.endswith(".npy") for n in names):
                return {"format": "legacy_npz", "best_score": None}
    return {"format": "legacy_pth", "best_score": None}


def save_model(
    model: Any,
    path: str | os.PathLike[str],
    *,
    metadata: dict[str, Any] | None = None,
    best_score: float | None = None,
    trainer_state: dict[str, Any] | None = None,
    only_if_better: bool = False,
    allow_custom: bool = False,
) -> bool:
    """Save a model in the unified pickle-free PyForgeAI v2 archive format using atomic replacement.

    Returns True if the checkpoint was written, or False if skipped because `only_if_better=True`
    and an existing checkpoint has an equal or higher `best_score`.
    """
    resolved_path = _validate_path(path)
    inner = model.get_internal_model() if hasattr(model, "get_internal_model") else model
    if inner is None:
        raise TypeError("Cannot save a model whose internal model is None (e.g., MockAdapter).")

    if only_if_better and os.path.exists(resolved_path):
        try:
            existing = inspect_checkpoint(resolved_path)
            existing_score = existing.get("best_score")
        except Exception:
            existing_score = None
        if existing_score is not None and math.isfinite(float(existing_score)):
            if best_score is None or not math.isfinite(float(best_score)) or float(best_score) <= float(existing_score):
                return False

    score_val = float(best_score) if (best_score is not None and math.isfinite(float(best_score))) else None

    if is_pyforge_model(inner):
        backend, in_size, out_size, hidden = infer_architecture(inner)
        canonical_weights = to_canonical_weights(inner)
        manifest: dict[str, Any] = {
            "format": "pyforgeai",
            "format_version": PYFORGE_FORMAT_VERSION,
            "model_kind": "pyforge_mlp",
            "backend": backend,
            "architecture": {
                "input_size": in_size,
                "output_size": out_size,
                "hidden_sizes": list(hidden),
                "activation": str(getattr(inner, "activation_name", "relu")),
                "output_activation": getattr(inner, "output_activation_name", None),
            },
            "num_weights": len(canonical_weights),
            "weight_shapes": [list(w.shape) for w in canonical_weights],
            "best_score": score_val,
            "metadata": metadata or {},
            "trainer_state": trainer_state or {},
        }
        _atomic_write_zip(resolved_path, manifest, canonical_weights)
        return True

    if is_torch_model(inner) or is_tf_model(inner):
        if not allow_custom:
            raise TypeError(
                f"Model '{type(inner).__name__}' is a custom model, not a PyForgeAI SimpleNN. "
                "PyForgeAI cannot reconstruct arbitrary custom classes from disk automatically. "
                "Pass `allow_custom=True` to `save_model(...)` and pass an instantiated model to "
                "`load_model(path, model=my_model)` when loading."
            )
        backend = "Pytorch" if is_torch_model(inner) else "Tensorflow"
        raw_weights = get_weights_np(inner)
        manifest = {
            "format": "pyforgeai",
            "format_version": PYFORGE_FORMAT_VERSION,
            "model_kind": "custom",
            "backend": backend,
            "custom_class": type(inner).__name__,
            "num_weights": len(raw_weights),
            "weight_shapes": [list(w.shape) for w in raw_weights],
            "best_score": score_val,
            "metadata": metadata or {},
            "trainer_state": trainer_state or {},
        }
        _atomic_write_zip(resolved_path, manifest, raw_weights)
        return True

    raise TypeError(f"Unsupported model type for saving: {type(inner).__name__}")


def _validate_explicit_arch(
    arch: dict[str, Any],
    input_size: int | None,
    output_size: int | None,
    hidden_sizes: Sequence[int] | None,
) -> None:
    ckpt_in = int(arch["input_size"])
    ckpt_out = int(arch["output_size"])
    ckpt_hidden = [int(h) for h in arch["hidden_sizes"]]
    if input_size is not None and int(input_size) != ckpt_in:
        raise ValueError(
            f"Architecture mismatch: expected input_size={int(input_size)}, but checkpoint has input_size={ckpt_in}."
        )
    if output_size is not None and int(output_size) != ckpt_out:
        raise ValueError(
            f"Architecture mismatch: expected output_size={int(output_size)}, but checkpoint has output_size={ckpt_out}."
        )
    if hidden_sizes is not None and [int(h) for h in hidden_sizes] != ckpt_hidden:
        raise ValueError(
            f"Architecture mismatch: expected hidden_sizes={list(hidden_sizes)}, "
            f"but checkpoint has hidden_sizes={ckpt_hidden}."
        )


def _load_legacy_npz(
    path: str,
    backend: str | None,
    model: Any | None,
    input_size: int | None,
    output_size: int | None,
    hidden_sizes: Sequence[int] | None,
    record_activations: bool,
) -> Any:
    with np.load(path, allow_pickle=False) as data:
        keys = sorted(data.files, key=lambda v: int(v.replace("arr_", "")) if v.startswith("arr_") else 0)
        tf_weights = [np.asarray(data[k], dtype=np.float32).copy() for k in keys]

    if not tf_weights:
        raise ValueError(f"Legacy .npz archive '{path}' contains no weight arrays.")

    if model is not None:
        inner = model.get_internal_model() if hasattr(model, "get_internal_model") else model
        if is_torch_model(inner):
            canonical = [w.T.copy() if w.ndim == 2 else w.copy() for w in tf_weights]
            set_weights_np(inner, canonical)
        else:
            set_weights_np(inner, tf_weights)
        return model

    in_sz = int(tf_weights[0].shape[0])
    out_sz = int(tf_weights[-2].shape[1]) if len(tf_weights) >= 2 and tf_weights[-2].ndim == 2 else int(tf_weights[-1].shape[0])
    inferred_hidden = [int(tf_weights[i].shape[1]) for i in range(0, max(0, len(tf_weights) - 2), 2)]
    arch = {"input_size": in_sz, "output_size": out_sz, "hidden_sizes": inferred_hidden}
    _validate_explicit_arch(arch, input_size, output_size, hidden_sizes)

    target_backend = normalize_backend_name(backend or "Tensorflow")
    built = build_model(
        target_backend,
        in_sz,
        out_sz,
        hidden_sizes=inferred_hidden,
        record_activations=record_activations,
    )
    if target_backend == "Pytorch":
        canonical = [w.T.copy() if w.ndim == 2 else w.copy() for w in tf_weights]
        set_weights_np(built, canonical)
    else:
        set_weights_np(built, tf_weights)
    return built


def _strip_duplicate_fc_keys(state_dict: dict[str, Any]) -> dict[str, Any]:
    has_hidden = any(k.startswith("hidden_layers.") for k in state_dict)
    if not has_hidden:
        return state_dict
    return {k: v for k, v in state_dict.items() if not (k.startswith("fc") and "." in k and k.split(".")[0][2:].isdigit())}


def _load_legacy_pth(
    path: str,
    backend: str | None,
    model: Any | None,
    input_size: int | None,
    output_size: int | None,
    hidden_sizes: Sequence[int] | None,
    record_activations: bool,
) -> Any:
    if torch is None:
        raise ImportError("PyTorch is required to load legacy .pth checkpoints.")

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported .pth checkpoint structure in '{path}'.")

    raw_sd = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(raw_sd, dict) or not raw_sd:
        raise ValueError(f"Checkpoint '{path}' does not contain a valid state_dict.")

    state_dict = _strip_duplicate_fc_keys(raw_sd)
    arch_meta = checkpoint.get("architecture", {}) if "model_state_dict" in checkpoint else {}

    if model is not None:
        inner = model.get_internal_model() if hasattr(model, "get_internal_model") else model
        if not is_torch_model(inner):
            raise TypeError(
                f"Cannot load legacy PyTorch .pth checkpoint into non-PyTorch model '{type(inner).__name__}'."
            )
        try:
            inner.load_state_dict(state_dict, strict=True)
        except RuntimeError as exc:
            raise ValueError(f"Strict weight loading failed for '{path}': {exc}") from exc
        return model

    has_hidden = any(k.startswith("hidden_layers.") for k in state_dict)
    if not has_hidden and "output_layer.weight" not in state_dict:
        raise ValueError(
            f"Legacy .pth checkpoint '{path}' does not match PyForgeAI MLP layers. "
            "Pass your instantiated model via `load_model(path, model=my_model)`."
        )

    indices = sorted(
        {
            int(k.split(".")[1])
            for k in state_dict
            if k.startswith("hidden_layers.") and k.endswith(".weight")
        }
    )
    inferred_hidden = [int(state_dict[f"hidden_layers.{idx}.weight"].shape[0]) for idx in indices]
    if indices:
        in_sz = int(state_dict[f"hidden_layers.{indices[0]}.weight"].shape[1])
    else:
        in_sz = int(state_dict["output_layer.weight"].shape[1])
    out_sz = int(state_dict["output_layer.weight"].shape[0])

    arch = {"input_size": in_sz, "output_size": out_sz, "hidden_sizes": inferred_hidden}
    _validate_explicit_arch(arch, input_size, output_size, hidden_sizes)

    saved_act = arch_meta.get("activation", "relu")
    saved_out_act = arch_meta.get("output_activation", None)
    torch_model = build_model(
        "Pytorch",
        in_sz,
        out_sz,
        hidden_sizes=inferred_hidden,
        activation=saved_act,
        output_activation=saved_out_act,
        record_activations=record_activations,
    )
    try:
        torch_model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"Strict weight loading failed for '{path}': {exc}") from exc

    target_backend = normalize_backend_name(backend or "Pytorch")
    if target_backend == "Tensorflow":
        load_tensorflow(optional=False)
        tf_model = build_model(
            "Tensorflow",
            in_sz,
            out_sz,
            hidden_sizes=inferred_hidden,
            activation=saved_act,
            output_activation=saved_out_act,
            record_activations=record_activations,
        )
        canonical = to_canonical_weights(torch_model)
        set_weights_np(tf_model, from_canonical_weights(canonical, "Tensorflow"))
        return tf_model
    return torch_model


def load_model(
    path: str | os.PathLike[str],
    backend: str | None = None,
    *,
    model: Any | None = None,
    input_size: int | None = None,
    output_size: int | None = None,
    hidden_sizes: Sequence[int] | None = None,
    record_activations: bool = True,
) -> Any:
    """Strictly load a saved model from a PyForgeAI archive (or legacy .npz/.pth checkpoint).

    Format is detected from file contents, not file extension. Architecture mismatches, missing files,
    corrupted archives, and custom models loaded without an instance raise explicit exceptions.
    """
    resolved_path = _validate_path(path)
    if not os.path.exists(resolved_path):
        raise FileNotFoundError(f"Model checkpoint not found: '{resolved_path}'")

    if zipfile.is_zipfile(resolved_path):
        with zipfile.ZipFile(resolved_path, mode="r") as zf:
            names = zf.namelist()
        if "manifest.json" in names:
            manifest, weights = _read_pyforge_zip(resolved_path)
            model_kind = manifest.get("model_kind", "pyforge_mlp")

            if model_kind == "custom":
                if model is None:
                    custom_cls = manifest.get("custom_class", "CustomModel")
                    raise ValueError(
                        f"Checkpoint '{resolved_path}' stores a custom model ({custom_cls}). "
                        "Pass an instantiated model via `load_model(path, model=my_model)`."
                    )
                set_weights_np(model, weights)
                return model

            arch = manifest["architecture"]
            _validate_explicit_arch(arch, input_size, output_size, hidden_sizes)

            if model is not None:
                inner = model.get_internal_model() if hasattr(model, "get_internal_model") else model
                if is_pyforge_model(inner):
                    target_backend, m_in, m_out, m_hidden = infer_architecture(inner)
                    _validate_explicit_arch(arch, m_in, m_out, m_hidden)
                elif is_torch_model(inner):
                    target_backend = "Pytorch"
                elif is_tf_model(inner):
                    target_backend = "Tensorflow"
                else:
                    raise TypeError(f"Unsupported target model type '{type(inner).__name__}'.")
                set_weights_np(inner, from_canonical_weights(weights, target_backend))
                return model

            target_backend = normalize_backend_name(backend or manifest.get("backend", "Pytorch"))
            built = build_model(
                target_backend,
                int(arch["input_size"]),
                int(arch["output_size"]),
                hidden_sizes=arch["hidden_sizes"],
                activation=arch.get("activation", "relu"),
                output_activation=arch.get("output_activation"),
                record_activations=record_activations,
            )
            set_weights_np(built, from_canonical_weights(weights, target_backend))
            return built

        if any(n.endswith(".npy") for n in names):
            return _load_legacy_npz(
                resolved_path,
                backend=backend,
                model=model,
                input_size=input_size,
                output_size=output_size,
                hidden_sizes=hidden_sizes,
                record_activations=record_activations,
            )

    return _load_legacy_pth(
        resolved_path,
        backend=backend,
        model=model,
        input_size=input_size,
        output_size=output_size,
        hidden_sizes=hidden_sizes,
        record_activations=record_activations,
    )
