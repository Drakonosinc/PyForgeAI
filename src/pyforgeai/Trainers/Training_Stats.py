from __future__ import annotations

import csv
import math
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any
import numpy as np


@dataclass
class TrainingStats:
    """Live queryable training metrics, history logs, CSV export, and sanity warnings."""

    trainer_type: str = "Trainer"
    iteration: int = 0
    individual: int = 0
    population_size: int = 1
    best_score: float = float("-inf")
    current_score: float = float("-inf")
    mean_score: float = float("-inf")
    epsilon: float | None = None
    mutation_rate: float | None = None
    history_iteration: list[float] = field(default_factory=list)
    history_best: list[float] = field(default_factory=list)
    history_mean: list[float] = field(default_factory=list)
    _epsilon_history: list[float | None] = field(default_factory=list)
    _mutation_history: list[float | None] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    _seen_warning_keys: set[str] = field(default_factory=set, repr=False)

    def reset(self) -> None:
        self.iteration = 0
        self.individual = 0
        self.best_score = float("-inf")
        self.current_score = float("-inf")
        self.mean_score = float("-inf")
        self.history_iteration.clear()
        self.history_best.clear()
        self.history_mean.clear()
        self._epsilon_history.clear()
        self._mutation_history.clear()
        self.warnings.clear()
        self._seen_warning_keys.clear()

    def _add_warning(self, key: str, message: str) -> None:
        if key not in self._seen_warning_keys:
            self._seen_warning_keys.add(key)
            self.warnings.append(message)

    def observe_state(self, state: np.ndarray | list[float]) -> None:
        arr = np.asarray(state, dtype=np.float32)
        if arr.size == 0:
            return
        if not np.all(np.isfinite(arr)):
            self._add_warning(
                "non_finite_state",
                "Input state contains NaN or Inf values; neural network outputs may become unstable.",
            )
            return
        max_abs = float(np.max(np.abs(arr)))
        if max_abs > 100.0:
            self._add_warning(
                "unnormalized_inputs",
                f"Large input magnitude detected ({max_abs:.1f} > 100). Normalize inputs to roughly [-1, 1] or [0, 1].",
            )

    def record_iteration(
        self,
        iteration: int,
        iteration_score: float,
        best_score: float,
        mean_score: float,
        *,
        epsilon: float | None = None,
        mutation_rate: float | None = None,
    ) -> None:
        self.iteration = int(iteration)
        self.current_score = float(iteration_score)
        self.best_score = float(best_score)
        self.mean_score = float(mean_score)
        self.epsilon = epsilon
        self.mutation_rate = mutation_rate

        self.history_iteration.append(self.current_score)
        self.history_best.append(self.best_score)
        self.history_mean.append(self.mean_score)
        self._epsilon_history.append(epsilon)
        self._mutation_history.append(mutation_rate)
        self._check_warnings()

    def _check_warnings(self, constant_window: int = 5, stagnation_window: int = 15) -> None:
        if len(self.history_iteration) >= constant_window:
            recent = self.history_iteration[-constant_window:]
            if all(math.isfinite(v) for v in recent) and (max(recent) - min(recent)) <= 1e-9:
                self._add_warning(
                    "constant_reward",
                    f"Score has remained constant ({recent[-1]:.3f}) for {constant_window} iterations. Check your reward function.",
                )

        if len(self.history_best) >= stagnation_window:
            window = self.history_best[-stagnation_window:]
            if all(math.isfinite(v) for v in window) and (max(window) - min(window)) <= 1e-6:
                self._add_warning(
                    "stagnant_score",
                    f"Best score has stagnated at {window[-1]:.3f} for {stagnation_window} iterations.",
                )

    def export_csv(self, path: str | os.PathLike[str]) -> str:
        """Export per-iteration training metrics to CSV atomically and return the written path."""
        resolved = os.fspath(path)
        abs_path = os.path.abspath(resolved)
        parent_dir = os.path.dirname(abs_path)
        if parent_dir and not os.path.exists(parent_dir):
            os.makedirs(parent_dir, exist_ok=True)

        fd, tmp_path = tempfile.mkstemp(dir=parent_dir or ".", prefix=".stats_", suffix=".csv")
        os.close(fd)
        try:
            with open(tmp_path, mode="w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["iteration", "iteration_score", "best_score", "mean_score", "epsilon", "mutation_rate"])
                for idx, (it_s, b_s, m_s, eps, mut) in enumerate(
                    zip(
                        self.history_iteration,
                        self.history_best,
                        self.history_mean,
                        self._epsilon_history,
                        self._mutation_history,
                    )
                ):
                    writer.writerow([
                        idx,
                        it_s,
                        b_s,
                        m_s,
                        "" if eps is None else eps,
                        "" if mut is None else mut,
                    ])
            os.replace(tmp_path, abs_path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise
        return str(resolved)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trainer_type": self.trainer_type,
            "iteration": self.iteration,
            "individual": self.individual,
            "population_size": self.population_size,
            "best_score": self.best_score,
            "current_score": self.current_score,
            "mean_score": self.mean_score,
            "epsilon": self.epsilon,
            "mutation_rate": self.mutation_rate,
            "warnings": list(self.warnings),
        }
