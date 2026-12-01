from __future__ import annotations

import math
import os
from typing import Any

from ..Interfaces.ITrainer import ITrainingCallback, TrainingResult
from ..Serialization.Model_Serializer import inspect_checkpoint, save_model


class EarlyStoppingCallback(ITrainingCallback):
    """Stop training early when `target_score` is reached or when score stops improving for `patience` iterations."""

    def __init__(
        self,
        patience: int | None = None,
        min_delta: float = 1e-4,
        target_score: float | None = None,
    ) -> None:
        self.patience = patience
        self.min_delta = float(min_delta)
        self.target_score = target_score
        self._best_seen = float("-inf")
        self._stagnant_iters = 0

    def on_training_start(self, trainer: Any) -> None:
        self._best_seen = float("-inf")
        self._stagnant_iters = 0

    def on_iteration_end(
        self,
        iteration: int,
        best_score: float,
        mean_score: float,
        trainer: Any,
    ) -> bool:
        if not math.isfinite(best_score):
            return False

        if self.target_score is not None and best_score >= self.target_score:
            return True

        if best_score > self._best_seen + self.min_delta:
            self._best_seen = best_score
            self._stagnant_iters = 0
        else:
            self._stagnant_iters += 1

        if self.patience is not None and self._stagnant_iters >= self.patience:
            return True
        return False


class CheckpointCallback(ITrainingCallback):
    """Automatically save the best model to `save_path` whenever a new record score is achieved."""

    def __init__(self, save_path: str) -> None:
        if not save_path or not isinstance(save_path, (str, os.PathLike)):
            raise ValueError("CheckpointCallback requires a valid `save_path`.")
        self.save_path = str(save_path)
        self._best_saved = float("-inf")

    def on_training_start(self, trainer: Any) -> None:
        self._best_saved = float("-inf")
        if os.path.exists(self.save_path):
            try:
                info = inspect_checkpoint(self.save_path)
                existing = info.get("best_score")
                if existing is not None and math.isfinite(float(existing)):
                    self._best_saved = float(existing)
            except Exception:
                pass

    def on_iteration_end(
        self,
        iteration: int,
        best_score: float,
        mean_score: float,
        trainer: Any,
    ) -> bool:
        if math.isfinite(best_score) and best_score > self._best_saved:
            best_model = getattr(trainer, "best_model", None)
            if best_model is not None:
                saved = save_model(best_model, self.save_path, best_score=best_score, only_if_better=True)
                if saved:
                    self._best_saved = best_score
        return False


class HistoryCallback(ITrainingCallback):
    """Track per-iteration scores, cumulative best scores, and mean scores for plotting or CSV export."""

    def __init__(self) -> None:
        self.iteration_scores: list[float] = []
        self.best_scores: list[float] = []
        self.mean_scores: list[float] = []

    def on_training_start(self, trainer: Any) -> None:
        self.iteration_scores.clear()
        self.best_scores.clear()
        self.mean_scores.clear()

    def on_iteration_end(
        self,
        iteration: int,
        best_score: float,
        mean_score: float,
        trainer: Any,
    ) -> bool:
        stats = getattr(trainer, "stats", None)
        current_score = float(stats.current_score) if stats is not None else float(best_score)
        self.iteration_scores.append(current_score)
        self.best_scores.append(float(best_score))
        self.mean_scores.append(float(mean_score))
        return False

    def on_training_end(self, result: TrainingResult, trainer: Any) -> None:
        pass
