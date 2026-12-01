from __future__ import annotations

from typing import Any, Sequence
import numpy as np

from .Neural_Network_Pytorch import SUPPORTED_ACTIVATIONS


def _apply_tf_activation(tf: Any, x: Any, name: str | None) -> Any:
    if name is None:
        return x
    if name == "relu":
        return tf.nn.relu(x)
    if name == "tanh":
        return tf.math.tanh(x)
    if name == "sigmoid":
        return tf.math.sigmoid(x)
    if name == "leaky_relu":
        return tf.nn.leaky_relu(x, alpha=0.01)
    if name == "elu":
        return tf.nn.elu(x)
    raise ValueError(f"Unsupported activation '{name}'. Choose from {list(SUPPORTED_ACTIVATIONS)}.")


def _make_keras_activation_layer(layers: Any, name: str | None) -> Any | None:
    if name is None:
        return None
    if name == "leaky_relu":
        return layers.LeakyReLU(negative_slope=0.01)
    if name == "elu":
        return layers.ELU(alpha=1.0)
    return layers.Activation(name)


class SimpleNN_Tensorflow:
    """Configurable multi-layer perceptron in TensorFlow/Keras with PyTorch parity and activation tracking."""

    _is_pyforge_model: bool = True

    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_sizes: Sequence[int] | None = None,
        activation: str = "relu",
        record_activations: bool = True,
        output_activation: str | None = None,
    ) -> None:
        try:
            import tensorflow as tf
            from tensorflow.keras import layers
        except ImportError as exc:
            raise ImportError("TensorFlow is not installed in the current environment.") from exc

        if int(input_size) <= 0 or int(output_size) <= 0:
            raise ValueError("input_size and output_size must be positive integers.")

        resolved_hidden = [128] if hidden_sizes is None else [int(h) for h in hidden_sizes]
        if any(h <= 0 for h in resolved_hidden):
            raise ValueError("All hidden layer sizes must be positive integers.")

        act_name = activation.lower()
        if act_name not in SUPPORTED_ACTIVATIONS:
            raise ValueError(f"Unsupported activation '{activation}'. Choose from {list(SUPPORTED_ACTIVATIONS)}.")

        out_act_name = output_activation.lower() if output_activation else None
        if out_act_name is not None and out_act_name not in SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"Unsupported output_activation '{output_activation}'. Choose from {list(SUPPORTED_ACTIVATIONS)}."
            )

        self._tf = tf
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.hidden_sizes = resolved_hidden
        self.activation_name = act_name
        self.output_activation_name = out_act_name
        self.record_activations = bool(record_activations)

        self.hidden_layers = [layers.Dense(h, activation=None) for h in self.hidden_sizes]
        self.output_layer = layers.Dense(self.output_size, activation=None)
        self.activations: np.ndarray | None = None
        self.layer_activations: list[np.ndarray] | None = None

        inputs = tf.keras.Input(shape=(self.input_size,), dtype=tf.float32)
        x = inputs
        for layer in self.hidden_layers:
            x = layer(x)
            act_layer = _make_keras_activation_layer(layers, self.activation_name)
            if act_layer is not None:
                x = act_layer(x)
        outputs = self.output_layer(x)
        out_act_layer = _make_keras_activation_layer(layers, self.output_activation_name)
        if out_act_layer is not None:
            outputs = out_act_layer(outputs)
        self._keras_model = tf.keras.Model(inputs=inputs, outputs=outputs)
        self.built = True

    @staticmethod
    def _normalize_vec(vec: np.ndarray) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float32).flatten()
        if v.size == 0:
            return v
        if v.size == 1:
            return 1.0 / (1.0 + np.exp(-np.clip(v, -15.0, 15.0)))
        vmin = float(np.min(v))
        vmax = float(np.max(v))
        span = vmax - vmin
        if span > 1e-6:
            return (v - vmin) / span
        return 1.0 / (1.0 + np.exp(-np.clip(v, -15.0, 15.0)))

    @property
    def trainable_variables(self) -> Any:
        return self._keras_model.trainable_variables

    @property
    def weights(self) -> Any:
        return self._keras_model.weights

    def get_weights(self) -> list[np.ndarray]:
        return [w.copy() for w in self._keras_model.get_weights()]

    def set_weights(self, weights: Sequence[np.ndarray]) -> None:
        expected = self._keras_model.weights
        if len(weights) != len(expected):
            raise ValueError(
                f"Expected {len(expected)} weight arrays for TensorFlow model, got {len(weights)}."
            )
        converted: list[np.ndarray] = []
        for idx, (target_var, w) in enumerate(zip(expected, weights)):
            arr = np.asarray(w, dtype=np.float32)
            target_shape = tuple(int(d) for d in target_var.shape)
            if arr.shape != target_shape:
                raise ValueError(
                    f"Weight shape mismatch at index {idx}: expected {target_shape}, got {arr.shape}."
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Weight array at index {idx} contains non-finite values (NaN or Inf).")
            converted.append(arr)
        self._keras_model.set_weights(converted)

    def forward(self, x: Any, training: bool = False) -> Any:
        tf = self._tf
        x_tensor = tf.convert_to_tensor(x, dtype=tf.float32)
        if len(x_tensor.shape) == 1:
            x_tensor = tf.expand_dims(x_tensor, axis=0)

        should_record = (
            self.record_activations
            and not training
            and tf.executing_eagerly()
            and (x_tensor.shape[0] == 1 or self.layer_activations is None)
        )
        recorded_layers: list[np.ndarray] = []
        if should_record:
            recorded_layers.append(self._normalize_vec(x_tensor[0].numpy()))

        for i, layer in enumerate(self.hidden_layers):
            x_tensor = _apply_tf_activation(tf, layer(x_tensor), self.activation_name)
            if should_record:
                norm_h = self._normalize_vec(x_tensor[0].numpy())
                recorded_layers.append(norm_h)
                if i == 0:
                    self.activations = norm_h.reshape(1, -1)

        out = _apply_tf_activation(tf, self.output_layer(x_tensor), self.output_activation_name)
        if should_record:
            norm_o = self._normalize_vec(out[0].numpy())
            recorded_layers.append(norm_o)
            if not self.hidden_layers:
                self.activations = norm_o.reshape(1, -1)
            self.layer_activations = recorded_layers
        return out

    def call(self, x: Any, training: bool = False) -> Any:
        return self.forward(x, training=training)

    def __call__(self, x: Any, training: bool = False) -> Any:
        return self.forward(x, training=training)
