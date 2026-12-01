from __future__ import annotations

from typing import Any, Callable, Sequence
import numpy as np

from ..Interfaces.IEnvironment import IEnvironment, IFitnessEnvironment


def unpack_step_result(
    step_out: tuple[Any, ...],
) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
    """Normalize a 3-, 4-, or 5-tuple environment step output into (next_state, reward, terminated, truncated, info)."""
    n = len(step_out)
    if n == 3:
        next_state, reward, done = step_out
        return (
            np.array(next_state, dtype=np.float32, copy=True),
            float(reward),
            bool(done),
            False,
            {},
        )
    if n == 4:
        next_state, reward, done, info = step_out
        info_dict = dict(info) if isinstance(info, dict) else {}
        if "terminated" in info_dict or "truncated" in info_dict:
            terminated = bool(info_dict.get("terminated", done))
            truncated = bool(info_dict.get("truncated", False))
        else:
            terminated = bool(done)
            truncated = False
        return (
            np.array(next_state, dtype=np.float32, copy=True),
            float(reward),
            terminated,
            truncated,
            info_dict,
        )
    if n == 5:
        next_state, reward, terminated, truncated, info = step_out
        info_dict = dict(info) if isinstance(info, dict) else {}
        return (
            np.array(next_state, dtype=np.float32, copy=True),
            float(reward),
            bool(terminated),
            bool(truncated),
            info_dict,
        )
    raise ValueError(f"Expected step() to return a 3-, 4-, or 5-tuple, got length {n}.")


class FunctionalFitnessEnvironment(IFitnessEnvironment):
    """Domain-agnostic adapter turning pure Python callables into an `IFitnessEnvironment`."""

    def __init__(
        self,
        target: Callable[[Any], float] | IFitnessEnvironment | None = None,
        batch_fitness_fn: Callable[[list[Any]], Sequence[float]] | None = None,
        stop_fn: Callable[[], bool] | None = None,
        on_generation_fn: Callable[[int], None] | None = None,
        on_best_fn: Callable[[Any], None] | None = None,
    ) -> None:
        if target is None and batch_fitness_fn is None:
            raise TypeError(
                "Must provide either `target` (a callable `fn(model) -> float` or `IFitnessEnvironment`) "
                "or `batch_fitness_fn` (`fn(population) -> Sequence[float]`)."
            )
        if target is not None and not isinstance(target, IFitnessEnvironment) and not callable(target):
            raise TypeError(
                f"Expected `target` to be a callable `fn(model) -> float` or an `IFitnessEnvironment`, got {type(target).__name__}."
            )
        self.target = target
        self._batch_fitness_fn = batch_fitness_fn
        self._stop_fn = stop_fn
        self._on_generation_fn = on_generation_fn
        self._on_best_fn = on_best_fn

    def evaluate_model(self, model: Any) -> float:
        if isinstance(self.target, IFitnessEnvironment):
            return float(self.target.evaluate_model(model))
        if callable(self.target):
            return float(self.target(model))
        if self._batch_fitness_fn is not None:
            scores = list(self._batch_fitness_fn([model]))
            if len(scores) != 1:
                raise ValueError(
                    f"batch_fitness_fn returned {len(scores)} scores for 1 model; expected 1."
                )
            return float(scores[0])
        raise RuntimeError("No single-model evaluation function configured.")

    def is_batch_population_target(self) -> bool:
        """Return True if this environment evaluates an entire population list at once."""
        if self._batch_fitness_fn is not None:
            return True
        if isinstance(self.target, IFitnessEnvironment):
            return type(self.target).evaluate_population is not IFitnessEnvironment.evaluate_population
        return False

    def evaluate_population(self, population: list[Any]) -> list[float] | None:
        if self._batch_fitness_fn is not None:
            scores = list(self._batch_fitness_fn(list(population)))
            return [float(s) for s in scores]
        if isinstance(self.target, IFitnessEnvironment):
            return self.target.evaluate_population(list(population))
        return None

    def evaluate_population_batch(self, population: Sequence[Any]) -> list[float]:
        res = self.evaluate_population(list(population))
        if res is not None:
            return res
        return [self.evaluate_model(m) for m in population]

    def should_stop(self) -> bool:
        stop_local = bool(self._stop_fn()) if self._stop_fn is not None else False
        stop_target = bool(self.target.should_stop()) if isinstance(self.target, IFitnessEnvironment) else False
        return stop_local or stop_target

    def on_generation_start(self, generation: int) -> None:
        gen = int(generation)
        if isinstance(self.target, IFitnessEnvironment):
            self.target.on_generation_start(gen)
        if self._on_generation_fn is not None:
            self._on_generation_fn(gen)

    def on_best_model(self, model: Any) -> None:
        if isinstance(self.target, IFitnessEnvironment):
            self.target.on_best_model(model)
        if self._on_best_fn is not None:
            self._on_best_fn(model)


class CallbackRLEnvironment(IEnvironment):
    """Creates a step-by-step RL environment from user-supplied callables (`reset_fn`, `step_fn`)."""

    def __init__(
        self,
        state_size: int,
        action_size: int,
        reset_fn: Callable[[], np.ndarray],
        step_fn: Callable[
            [Any],
            tuple[np.ndarray, float, bool]
            | tuple[np.ndarray, float, bool, dict[str, Any]]
            | tuple[np.ndarray, float, bool, bool, dict[str, Any]],
        ],
        stop_fn: Callable[[], bool] | None = None,
    ) -> None:
        if int(state_size) <= 0 or int(action_size) <= 0:
            raise ValueError("state_size and action_size must be positive integers.")
        self._state_size = int(state_size)
        self._action_size = int(action_size)
        self._reset_fn = reset_fn
        self._step_fn = step_fn
        self._stop_fn = stop_fn

    @property
    def state_size(self) -> int:
        return self._state_size

    @property
    def action_size(self) -> int:
        return self._action_size

    def reset(self) -> np.ndarray:
        return np.array(self._reset_fn(), dtype=np.float32, copy=True)

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        result = self._step_fn(action)
        return unpack_step_result(result)

    def should_stop(self) -> bool:
        return bool(self._stop_fn()) if self._stop_fn is not None else False
