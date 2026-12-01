from __future__ import annotations

import os
from typing import Any, Callable
import numpy as np

from .Adapters import wrap_model
from .Interfaces.IAIModel import IAIModel
from .Models.Model_Builder import is_tf_model, is_torch_model, normalize_backend_name
from .Serialization.Model_Serializer import load_model, save_model
from .Trainers.Q_Learning import QLearningTrainer


class AIController:
    """Runtime AI controller managing inference adapters and optional step-by-step Q-Learning transitions."""

    def __init__(
        self,
        model: Any = None,
        state_provider: Callable[[], np.ndarray] | None = None,
        action_dispatcher: Callable[[int | list[int] | np.ndarray], None] | None = None,
        default_backend: str | None = None,
        action_mode: str = "discrete",
    ) -> None:
        self.state_provider = state_provider
        self.action_dispatcher = action_dispatcher
        self.default_backend = normalize_backend_name(default_backend) if default_backend is not None else None
        self.action_mode = str(action_mode).strip().lower()

        self.model_adapter: IAIModel | None = None
        self.prev_state: np.ndarray | None = None
        self.prev_action: int | None = None
        self.prev_reward: float = 0.0

        if model is not None:
            if isinstance(model, (str, os.PathLike)):
                self.manual_load_model(model, backend=self.default_backend)
            else:
                self.set_runtime_model(model)

    def set_model(self, model_adapter: IAIModel) -> None:
        if not isinstance(model_adapter, IAIModel):
            raise TypeError(f"Expected an IAIModel adapter, got {type(model_adapter).__name__}.")
        self.model_adapter = model_adapter

    def clear_model(self) -> None:
        self.model_adapter = None

    def set_runtime_model(self, model: Any, type_model: str | None = None) -> IAIModel:
        """Wrap and bind a raw PyTorch/TensorFlow model or IAIModel adapter, detecting backend from the model."""
        if model is None:
            raise ValueError("Cannot set runtime model to None. Use clear_model() to unbind.")
        if isinstance(model, IAIModel):
            self.model_adapter = model
            return self.model_adapter

        current_internal = self.model_adapter.get_internal_model() if self.model_adapter is not None else None
        if current_internal is model:
            return self.model_adapter

        if type_model is not None:
            requested = normalize_backend_name(type_model)
            if requested == "Pytorch" and not is_torch_model(model):
                raise TypeError(
                    f"Backend mismatch: type_model='Pytorch' was requested, but got '{type(model).__name__}'."
                )
            if requested == "Tensorflow" and not is_tf_model(model):
                raise TypeError(
                    f"Backend mismatch: type_model='Tensorflow' was requested, but got '{type(model).__name__}'."
                )

        self.model_adapter = wrap_model(model)
        return self.model_adapter

    def get_state(self) -> np.ndarray:
        if self.state_provider is not None:
            return np.array(self.state_provider(), dtype=np.float32, copy=True)
        if self.prev_state is not None:
            return self.prev_state.copy()
        raise RuntimeError("No state_provider configured and no previous state available.")

    @staticmethod
    def softmax(x: np.ndarray | list[float]) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32).flatten()
        exp_x = np.exp(arr - np.max(arr))
        total = np.sum(exp_x)
        return exp_x / total if total != 0.0 else np.full_like(arr, 1.0 / max(1, len(arr)))

    def predict(self, state: np.ndarray | list[float] | None = None) -> np.ndarray | None:
        if self.model_adapter is None:
            return None
        obs = np.asarray(state, dtype=np.float32) if state is not None else self.get_state()
        return self.model_adapter.predict(obs)

    def select_action(
        self,
        state: np.ndarray | list[float] | None = None,
        deterministic: bool = True,
        action_mode: str | None = None,
    ) -> int | list[int] | np.ndarray | None:
        if self.model_adapter is None:
            return None
        obs = np.asarray(state, dtype=np.float32) if state is not None else self.get_state()
        mode = action_mode or self.action_mode
        action = self.model_adapter.predict_action(obs, deterministic=deterministic, action_mode=mode)
        if self.action_dispatcher is not None:
            self.action_dispatcher(action)
        return action

    def step_qlearning(
        self,
        current_state: np.ndarray | list[float],
        current_reward: float,
        done: bool = False,
        *,
        trainer: QLearningTrainer,
        use_reward_delta: bool = False,
        terminated: bool | None = None,
    ) -> int:
        """Process one Q-Learning frame: record transition from previous frame, optimize, and return next action."""
        if trainer is None:
            raise ValueError("`trainer` is required in step_qlearning(...).")

        curr_state_arr = np.array(current_state, dtype=np.float32, copy=True)
        term_flag = bool(done if terminated is None else terminated)

        if self.prev_state is not None and self.prev_action is not None:
            step_reward = (float(current_reward) - self.prev_reward) if use_reward_delta else float(current_reward)
            trainer.store_experience(
                self.prev_state,
                self.prev_action,
                step_reward,
                curr_state_arr,
                term_flag,
            )

        action = trainer.get_action(curr_state_arr)
        if self.action_dispatcher is not None:
            self.action_dispatcher(action)

        self.prev_state = curr_state_arr
        self.prev_action = action
        self.prev_reward = float(current_reward)
        if done:
            self.reset_qlearning_state()
        return action

    def reset_qlearning_state(self) -> None:
        self.prev_state = None
        self.prev_action = None
        self.prev_reward = 0.0

    def manual_save_model(self, path: str) -> None:
        if self.model_adapter is None:
            raise RuntimeError("No model bound to AIController.")
        internal = self.model_adapter.get_internal_model()
        if internal is not None:
            save_model(internal, path)
        else:
            self.model_adapter.save(path)

    def manual_load_model(
        self,
        path: str | os.PathLike[str],
        backend: str | None = None,
        input_size: int | None = None,
        output_size: int | None = None,
        hidden_sizes: list[int] | None = None,
    ) -> IAIModel:
        loaded = load_model(
            path=path,
            backend=backend or self.default_backend,
            input_size=input_size,
            output_size=output_size,
            hidden_sizes=hidden_sizes,
        )
        return self.set_runtime_model(loaded)
