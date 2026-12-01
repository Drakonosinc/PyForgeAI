from __future__ import annotations

from typing import Any
import numpy as np

from ..Interfaces.IEnvironment import IEnvironment
from .Game_Bridge_Env import unpack_step_result


def _infer_space_size(space: Any, role: str) -> int:
    if hasattr(space, "n"):
        return int(space.n)
    if hasattr(space, "shape") and space.shape is not None and len(space.shape) > 0:
        return int(np.prod(space.shape))
    raise TypeError(f"Unsupported Gymnasium {role} space: {type(space).__name__}.")


class GymnasiumEnvironment(IEnvironment):
    """Adapter wrapping any `gymnasium.Env` (or Gym-compatible env) as a PyForgeAI `IEnvironment`."""

    def __init__(self, gym_env: Any) -> None:
        if gym_env is None or not hasattr(gym_env, "reset") or not hasattr(gym_env, "step"):
            raise TypeError("Expected a valid Gymnasium environment with `reset()` and `step()` methods.")
        self.env = gym_env
        self._state_size = _infer_space_size(gym_env.observation_space, "observation")
        self._action_size = _infer_space_size(gym_env.action_space, "action")

    @property
    def state_size(self) -> int:
        return self._state_size

    @property
    def action_size(self) -> int:
        return self._action_size

    @property
    def action_bounds(self) -> tuple[float, float] | None:
        space = getattr(self.env, "action_space", None)
        if space is not None and hasattr(space, "low") and hasattr(space, "high"):
            return float(np.min(space.low)), float(np.max(space.high))
        return None

    def reset(self, seed: int | None = None) -> np.ndarray:
        out = self.env.reset(seed=seed) if seed is not None else self.env.reset()
        obs = out[0] if isinstance(out, tuple) else out
        return np.array(obs, dtype=np.float32, copy=True).flatten()

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        next_obs, reward, terminated, truncated, info = unpack_step_result(self.env.step(action))
        return next_obs.flatten(), reward, terminated, truncated, info

    def close(self) -> None:
        if hasattr(self.env, "close"):
            self.env.close()
