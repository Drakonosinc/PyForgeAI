from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
import random
from typing import Any, Callable, Iterator, Sequence
import numpy as np

from ..Adapters import wrap_model
from ..Environments.Game_Bridge_Env import FunctionalFitnessEnvironment, unpack_step_result
from ..Interfaces.IAIModel import IAIModel
from ..Interfaces.IEnvironment import IEnvironment, IFitnessEnvironment
from ..Interfaces.ITrainer import ITrainer, ITrainingCallback, TrainingResult
from ..Models.Model_Builder import (
    build_model,
    clone_model,
    ensure_built_if_tf,
    get_weights_np,
    normalize_backend_name,
    set_weights_np,
)
from ..Serialization.Model_Serializer import inspect_checkpoint, load_model, save_model
from .Training_Stats import TrainingStats

_VALID_SELECTION_METHODS = ("tournament", "rank", "roulette")
_VALID_ACTION_MODES = ("discrete", "multi_binary", "continuous")


def _new_model(
    type_model: str,
    input_size: int,
    output_size: int,
    hidden_sizes: Sequence[int] | None = None,
    activation: str = "relu",
    record_activations: bool = True,
    output_activation: str | None = None,
    seed: int | None = None,
) -> Any:
    model = build_model(
        type_model,
        input_size,
        output_size,
        hidden_sizes=hidden_sizes,
        activation=activation,
        record_activations=record_activations,
        output_activation=output_activation,
        seed=seed,
    )
    ensure_built_if_tf(model, input_size)
    return model


class _RLEnvFitnessAdapter(IFitnessEnvironment):
    """Wraps any step-by-step `IEnvironment` as an `IFitnessEnvironment` with optional per-trial seeding."""

    def __init__(
        self,
        env: IEnvironment,
        action_mode: str = "discrete",
        max_steps: int = 2000,
    ) -> None:
        self.env = env
        self.action_mode = action_mode
        self.max_steps = int(max_steps)
        self.current_seed: int | None = None

    def evaluate_model(self, model: Any) -> float:
        adapter = wrap_model(model)
        if self.current_seed is not None:
            try:
                state = self.env.reset(seed=self.current_seed)
            except TypeError:
                state = self.env.reset()
        else:
            state = self.env.reset()

        total_reward = 0.0
        steps = 0
        action_bounds = getattr(self.env, "action_bounds", None)
        while steps < self.max_steps:
            if self.env.should_stop():
                break
            action = adapter.predict_action(
                state,
                deterministic=True,
                action_mode=self.action_mode,
                action_bounds=action_bounds,
            )
            state, reward, terminated, truncated, _ = unpack_step_result(self.env.step(action))
            total_reward += float(reward)
            steps += 1
            if terminated or truncated:
                break
        return float(total_reward)

    def should_stop(self) -> bool:
        return self.env.should_stop()


def _coerce_fitness_env(
    target: Callable[[Any], float] | IFitnessEnvironment | IEnvironment | None = None,
    batch_fitness_fn: Callable[[list[Any]], Sequence[float]] | None = None,
    stop_fn: Callable[[], bool] | None = None,
    on_generation_fn: Callable[[int], None] | None = None,
    on_best_fn: Callable[[Any], None] | None = None,
    action_mode: str = "discrete",
) -> FunctionalFitnessEnvironment:
    if isinstance(target, IEnvironment) and not isinstance(target, IFitnessEnvironment):
        target = _RLEnvFitnessAdapter(target, action_mode=action_mode)

    if (
        isinstance(target, FunctionalFitnessEnvironment)
        and batch_fitness_fn is None
        and stop_fn is None
        and on_generation_fn is None
        and on_best_fn is None
    ):
        return target

    return FunctionalFitnessEnvironment(
        target=target,
        batch_fitness_fn=batch_fitness_fn,
        stop_fn=stop_fn,
        on_generation_fn=on_generation_fn,
        on_best_fn=on_best_fn,
    )


def fitness_function(
    model: Any,
    target: Callable[[Any], float] | IFitnessEnvironment | IEnvironment,
) -> float | list[float]:
    """Evaluate a single model (or a population list) against an environment or callable."""
    env = _coerce_fitness_env(target)
    if isinstance(model, (list, tuple)) and env.is_batch_population_target():
        return env.evaluate_population_batch(model)
    return env.evaluate_model(model)


def initialize_population(
    type_model: str,
    size: int,
    input_size: int,
    output_size: int,
    hidden_sizes: Sequence[int] | None = None,
    activation: str = "relu",
    record_activations: bool = True,
    output_activation: str | None = None,
    seed: int | None = None,
) -> list[Any]:
    """Create an initial population of neural networks with random weights."""
    return [
        _new_model(
            type_model,
            input_size,
            output_size,
            hidden_sizes=hidden_sizes,
            activation=activation,
            record_activations=record_activations,
            output_activation=output_activation,
            seed=(None if seed is None else int(seed) + idx),
        )
        for idx in range(int(size))
    ]


def _validate_scores(scores: Sequence[float], expected_len: int, context: str) -> list[float]:
    if len(scores) != expected_len:
        raise ValueError(f"{context} returned {len(scores)} scores, expected {expected_len}.")
    validated: list[float] = []
    for idx, raw in enumerate(scores):
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"{context} returned non-finite score {raw!r} at index {idx}.")
        validated.append(val)
    return validated


def evaluate_population(
    population: Sequence[Any],
    target: Callable[[Any], float] | IFitnessEnvironment | IEnvironment,
    num_trials: int = 3,
    num_workers: int = 1,
    generation_seed: int | None = None,
) -> tuple[list[Any], list[float]]:
    """Evaluate every individual over `num_trials` episodes and return RAW (unshifted) mean fitness scores.

    If `should_stop()` triggers mid-generation, partial results are discarded and `([], [])` is returned.
    """
    env = _coerce_fitness_env(target)
    pop_list = list(population)
    if not pop_list or env.should_stop():
        return [], []

    trials = max(1, int(num_trials))
    rl_adapter = env.target if isinstance(env.target, _RLEnvFitnessAdapter) else None

    if env.is_batch_population_target():
        accumulated = [0.0] * len(pop_list)
        for _ in range(trials):
            if env.should_stop():
                return [], []
            raw_batch = env.evaluate_population_batch(pop_list)
            batch_scores = _validate_scores(raw_batch, len(pop_list), "batch_fitness_fn / evaluate_population")
            if env.should_stop():
                return [], []
            accumulated = [acc + s for acc, s in zip(accumulated, batch_scores)]
        raw_scores = [acc / trials for acc in accumulated]
        return pop_list, raw_scores

    if int(num_workers) > 1 and rl_adapter is None:
        def _eval_one(model: Any) -> float:
            total = 0.0
            for _ in range(trials):
                if env.should_stop():
                    raise InterruptedError()
                score = float(env.evaluate_model(model))
                if not math.isfinite(score):
                    raise ValueError(f"Fitness evaluation returned non-finite score {score!r}.")
                total += score
            return total / trials

        with ThreadPoolExecutor(max_workers=int(num_workers)) as pool:
            try:
                raw_scores = list(pool.map(_eval_one, pop_list))
            except InterruptedError:
                return [], []
        if env.should_stop():
            return [], []
        return pop_list, raw_scores

    raw_scores: list[float] = []
    for model in pop_list:
        if env.should_stop():
            return [], []
        trial_scores: list[float] = []
        for t_idx in range(trials):
            if env.should_stop():
                return [], []
            if rl_adapter is not None and generation_seed is not None:
                rl_adapter.current_seed = int(generation_seed) + t_idx
            score = float(env.evaluate_model(model))
            if env.should_stop():
                return [], []
            if not math.isfinite(score):
                raise ValueError(f"Fitness evaluation returned non-finite score {score!r}.")
            trial_scores.append(score)
        raw_scores.append(sum(trial_scores) / len(trial_scores))

    return pop_list, raw_scores


def select_parents(
    population: Sequence[Any],
    fitness_scores: Sequence[float],
    num_parents: int,
    method: str = "tournament",
    tournament_size: int = 3,
    rng: random.Random | None = None,
) -> list[Any]:
    """Select `num_parents` individuals using scale-invariant tournament, rank, or shifted roulette selection."""
    if len(population) != len(fitness_scores) or len(population) == 0:
        raise ValueError("population and fitness_scores must be non-empty and have the same length.")
    if int(num_parents) <= 0:
        return []

    mode = str(method).strip().lower()
    if mode not in _VALID_SELECTION_METHODS:
        raise ValueError(f"Unknown selection_method '{method}'. Choose from {list(_VALID_SELECTION_METHODS)}.")

    rand = rng or random
    pop = list(population)
    scores = [float(s) for s in fitness_scores]

    if mode == "tournament":
        k = min(max(2, int(tournament_size)), len(pop))
        selected: list[Any] = []
        for _ in range(int(num_parents)):
            contenders = rand.sample(range(len(pop)), k)
            winner_idx = max(contenders, key=lambda idx: scores[idx])
            selected.append(pop[winner_idx])
        return selected

    sorted_indices = sorted(range(len(pop)), key=lambda idx: scores[idx], reverse=True)
    if mode == "rank":
        n = len(sorted_indices)
        ranked_pop = [pop[idx] for idx in sorted_indices]
        rank_weights = [float(n - rank) for rank in range(n)]
        return rand.choices(ranked_pop, weights=rank_weights, k=int(num_parents))

    # Local shift inside roulette only — raw fitness_scores are never mutated
    top_count = max(2, len(sorted_indices) // 2)
    top_indices = sorted_indices[:top_count]
    top_pop = [pop[idx] for idx in top_indices]
    top_raw = [scores[idx] for idx in top_indices]
    min_top = min(top_raw)
    weights = [max(1e-6, (s - min_top) + 1.0) for s in top_raw]
    return rand.choices(top_pop, weights=weights, k=int(num_parents))


def crossover(
    parent1: Any,
    parent2: Any,
    type_model: str,
    input_size: int,
    output_size: int,
    hidden_sizes: Sequence[int] | None = None,
    activation: str | None = None,
    record_activations: bool | None = None,
    output_activation: str | None = None,
    rng: np.random.Generator | None = None,
    target_children: tuple[Any, Any] | None = None,
) -> tuple[Any, Any]:
    """Uniform parameter-tensor crossover producing two offspring models preserving parent architecture & activations."""
    inner1 = parent1.get_internal_model() if hasattr(parent1, "get_internal_model") else parent1
    resolved_act = activation if activation is not None else str(getattr(inner1, "activation_name", "relu"))
    resolved_rec = record_activations if record_activations is not None else bool(getattr(inner1, "record_activations", True))
    resolved_out_act = (
        output_activation
        if output_activation is not None
        else getattr(inner1, "output_activation_name", None)
    )

    w1 = get_weights_np(parent1)
    w2 = get_weights_np(parent2)
    np_rng = rng or np.random.default_rng()
    child1_w: list[np.ndarray] = []
    child2_w: list[np.ndarray] = []
    for a, b in zip(w1, w2):
        mask = np_rng.random(a.shape) > 0.5
        child1_w.append(np.where(mask, a, b))
        child2_w.append(np.where(mask, b, a))

    if target_children is not None:
        child1, child2 = target_children
    else:
        child1 = _new_model(
            type_model,
            input_size,
            output_size,
            hidden_sizes=hidden_sizes,
            activation=resolved_act,
            record_activations=resolved_rec,
            output_activation=resolved_out_act,
        )
        child2 = _new_model(
            type_model,
            input_size,
            output_size,
            hidden_sizes=hidden_sizes,
            activation=resolved_act,
            record_activations=resolved_rec,
            output_activation=resolved_out_act,
        )
    set_weights_np(child1, child1_w)
    set_weights_np(child2, child2_w)
    return child1, child2


def mutate(
    model: Any,
    mutation_rate: float = 0.05,
    mutation_strength: float = 0.1,
    strong_mutation_rate: float = 0.0,
    strong_mutation_strength: float = 0.5,
    rng: np.random.Generator | None = None,
) -> Any:
    """Apply fine Gaussian mutation and optional strong mutation impulses to model weights."""
    np_rng = rng or np.random.default_rng()
    weights = get_weights_np(model)
    mutated: list[np.ndarray] = []
    for w in weights:
        mask = np_rng.random(w.shape) < float(mutation_rate)
        noise = np_rng.standard_normal(w.shape) * float(mutation_strength)
        updated = w + noise * mask
        if strong_mutation_rate > 0.0:
            strong_mask = np_rng.random(w.shape) < float(strong_mutation_rate)
            strong_noise = np.clip(
                np_rng.standard_normal(w.shape) * float(strong_mutation_strength),
                -1.0,
                1.0,
            )
            updated = updated + strong_noise * strong_mask
        mutated.append(updated.astype(np.float32, copy=False))
    set_weights_np(model, mutated)
    return model


class GeneticTrainer(ITrainer):
    """Modular Neuroevolution trainer supporting both batch/callable evaluation and frame-by-frame game loops."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        type_model: str = "Pytorch",
        hidden_sizes: Sequence[int] | None = None,
        activation: str = "relu",
        output_activation: str | None = None,
        record_activations: bool = True,
        generations: int = 100,
        population_size: int = 20,
        mutation_rate: float = 0.05,
        mutation_strength: float = 0.1,
        strong_mutation_rate: float = 0.0,
        max_mutation_rate: float | None = None,
        elitism: int = 2,
        num_trials: int = 1,
        adaptive_mutation: bool = True,
        diversity_interval: int = 0,
        diversity_ratio: float = 0.2,
        selection_method: str = "tournament",
        tournament_size: int = 3,
        action_mode: str = "discrete",
        seed: int | None = None,
        resume_from: str | os.PathLike[str] | None = None,
        num_workers: int = 1,
        save_path: str | None = None,
        callbacks: Sequence[ITrainingCallback] | None = None,
        verbose: bool = True,
    ) -> None:
        if int(input_size) <= 0 or int(output_size) <= 0:
            raise ValueError("input_size and output_size must be positive integers.")
        if int(population_size) < 2:
            raise ValueError("population_size must be at least 2.")
        if int(generations) < 1:
            raise ValueError("generations must be at least 1.")
        if int(elitism) < 0 or int(elitism) > int(population_size):
            raise ValueError(f"elitism must be between 0 and population_size ({int(population_size)}), got {elitism}.")
        if int(num_trials) < 1:
            raise ValueError("num_trials must be at least 1.")
        if not (0.0 <= float(mutation_rate) <= 1.0):
            raise ValueError("mutation_rate must be in [0.0, 1.0].")
        if not (0.0 <= float(strong_mutation_rate) <= 1.0):
            raise ValueError("strong_mutation_rate must be in [0.0, 1.0].")
        if float(mutation_strength) < 0.0:
            raise ValueError("mutation_strength must be non-negative.")
        if str(selection_method).strip().lower() not in _VALID_SELECTION_METHODS:
            raise ValueError(
                f"Unknown selection_method '{selection_method}'. Choose from {list(_VALID_SELECTION_METHODS)}."
            )
        if str(action_mode).strip().lower() not in _VALID_ACTION_MODES:
            raise ValueError(
                f"Unsupported action_mode '{action_mode}'. Choose from {list(_VALID_ACTION_MODES)}."
            )

        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.type_model = normalize_backend_name(type_model)
        self.hidden_sizes = [128] if hidden_sizes is None else [int(h) for h in hidden_sizes]
        self.activation = str(activation).lower()
        self.output_activation = output_activation.lower() if output_activation else None
        self.record_activations = bool(record_activations)
        self.generations = int(generations)
        self.population_size = int(population_size)
        self.initial_mutation_rate = float(mutation_rate)
        self.mutation_rate = float(mutation_rate)
        self.mutation_strength = float(mutation_strength)
        self.strong_mutation_rate = float(strong_mutation_rate)
        self.max_mutation_rate = (
            float(max_mutation_rate)
            if max_mutation_rate is not None
            else min(1.0, max(0.15, self.initial_mutation_rate * 2.0))
        )
        self.elitism = int(elitism)
        self.num_trials = int(num_trials)
        self.adaptive_mutation = bool(adaptive_mutation)
        self.diversity_interval = int(diversity_interval)
        self.diversity_ratio = float(diversity_ratio)
        self.selection_method = str(selection_method).strip().lower()
        self.tournament_size = int(tournament_size)
        self.action_mode = str(action_mode).strip().lower()
        self.seed = seed
        self.resume_from = str(resume_from) if resume_from is not None else None
        self.num_workers = max(1, int(num_workers))
        self.save_path = str(save_path) if save_path is not None else None
        self.callbacks = list(callbacks) if callbacks else []
        self.verbose = bool(verbose)

        self._py_rng = random.Random(seed)
        self._np_rng = np.random.default_rng(seed)

        self.best_model: Any = None
        self.best_fitness: float = float("-inf")
        self.last_result: TrainingResult | None = None
        self.stats = TrainingStats(
            trainer_type=f"GeneticTrainer({self.type_model})",
            population_size=self.population_size,
            mutation_rate=self.mutation_rate,
        )

        # Frame-by-frame loop state
        self._population: list[Any] = []
        self._scratch_population: list[Any] = []
        self._adapters: list[IAIModel] = []
        self._current_individual: int = 0
        self._current_generation: int = 0
        self._trial_scores: list[list[float]] = []
        self._current_rewards: list[float] = []
        self._agent_alive: list[bool] = []
        self._loop_started: bool = False
        self.generation_finished: bool = False

    def _build_individual(self, seed: int | None = None) -> Any:
        return _new_model(
            self.type_model,
            self.input_size,
            self.output_size,
            hidden_sizes=self.hidden_sizes,
            activation=self.activation,
            record_activations=self.record_activations,
            output_activation=self.output_activation,
            seed=seed,
        )

    def _init_population_list(self) -> list[Any]:
        pop = [
            self._build_individual(seed=(None if self.seed is None else int(self.seed) + idx))
            for idx in range(self.population_size)
        ]
        if self.resume_from:
            info = inspect_checkpoint(self.resume_from)
            champion = load_model(
                self.resume_from,
                backend=self.type_model,
                input_size=self.input_size,
                output_size=self.output_size,
                hidden_sizes=self.hidden_sizes,
                record_activations=self.record_activations,
            )
            champ_weights = get_weights_np(champion)
            set_weights_np(pop[0], champ_weights)
            for idx in range(1, self.population_size):
                set_weights_np(pop[idx], champ_weights)
                mutate(
                    pop[idx],
                    mutation_rate=max(0.05, self.initial_mutation_rate),
                    mutation_strength=max(0.05, self.mutation_strength),
                    rng=self._np_rng,
                )
            self.best_model = clone_model(champion)
            prev_score = info.get("best_score")
            if prev_score is not None and math.isfinite(float(prev_score)):
                self.best_fitness = float(prev_score)
            trainer_state = info.get("trainer_state") or {}
            if "generation" in trainer_state:
                self._current_generation = int(trainer_state["generation"])
        return pop

    def _ensure_loop_initialized(self) -> None:
        if self._population:
            return
        self._py_rng = random.Random(self.seed)
        self._np_rng = np.random.default_rng(self.seed)
        self.best_fitness = float("-inf")
        self.best_model = None
        self.mutation_rate = self.initial_mutation_rate
        self._current_generation = 0
        self._population = self._init_population_list()
        self._scratch_population = [self._build_individual() for _ in range(self.population_size)]
        self._adapters = [wrap_model(m) for m in self._population]
        self._reset_generation_buffers()
        self.stats.reset()
        self.stats.population_size = self.population_size
        self.stats.mutation_rate = self.mutation_rate
        self._loop_started = True
        for cb in self.callbacks:
            cb.on_training_start(self)

    def _reset_generation_buffers(self) -> None:
        self._current_individual = 0
        self._trial_scores = [[] for _ in range(self.population_size)]
        self._current_rewards = [0.0] * self.population_size
        self._agent_alive = [True] * self.population_size

    def _evolve_population_in_place(self, evaluated_population: list[Any], raw_scores: list[float], generation: int) -> None:
        """Compute next generation into pre-allocated scratch models and swap buffers without allocations."""
        sorted_pop = [
            model
            for _, model in sorted(
                zip(raw_scores, evaluated_population),
                key=lambda pair: pair[0],
                reverse=True,
            )
        ]

        next_idx = 0
        for i in range(min(self.elitism, len(sorted_pop))):
            set_weights_np(self._scratch_population[next_idx], get_weights_np(sorted_pop[i]))
            next_idx += 1

        num_offsprings = self.population_size - next_idx
        parents = select_parents(
            evaluated_population,
            raw_scores,
            max(2, num_offsprings),
            method=self.selection_method,
            tournament_size=self.tournament_size,
            rng=self._py_rng,
        )

        pair_idx = 0
        while next_idx + 1 < self.population_size and pair_idx + 1 < len(parents):
            c1 = self._scratch_population[next_idx]
            c2 = self._scratch_population[next_idx + 1]
            crossover(
                parents[pair_idx],
                parents[pair_idx + 1],
                self.type_model,
                self.input_size,
                self.output_size,
                hidden_sizes=self.hidden_sizes,
                activation=self.activation,
                record_activations=self.record_activations,
                output_activation=self.output_activation,
                rng=self._np_rng,
                target_children=(c1, c2),
            )
            mutate(
                c1,
                self.mutation_rate,
                self.mutation_strength,
                strong_mutation_rate=self.strong_mutation_rate,
                rng=self._np_rng,
            )
            mutate(
                c2,
                self.mutation_rate,
                self.mutation_strength,
                strong_mutation_rate=self.strong_mutation_rate,
                rng=self._np_rng,
            )
            next_idx += 2
            pair_idx += 2

        while next_idx < self.population_size:
            extra_parent = self._py_rng.choice(parents)
            extra_child = self._scratch_population[next_idx]
            set_weights_np(extra_child, get_weights_np(extra_parent))
            mutate(
                extra_child,
                self.mutation_rate,
                self.mutation_strength,
                strong_mutation_rate=self.strong_mutation_rate,
                rng=self._np_rng,
            )
            next_idx += 1

        if (
            self.diversity_interval > 0
            and generation > 0
            and generation % self.diversity_interval == 0
        ):
            num_random = max(1, int(self.population_size * self.diversity_ratio))
            num_keep = max(self.elitism, self.population_size - num_random)
            for idx in range(num_keep, self.population_size):
                fresh = self._build_individual()
                set_weights_np(self._scratch_population[idx], get_weights_np(fresh))

        self._population, self._scratch_population = self._scratch_population, self._population
        self._adapters = [wrap_model(m) for m in self._population]

    def _record_generation_and_update(
        self,
        generation: int,
        evaluated_population: list[Any],
        raw_scores: list[float],
        env: FunctionalFitnessEnvironment | None = None,
    ) -> tuple[float, float, bool]:
        current_best = float(max(raw_scores))
        mean_fitness = float(sum(raw_scores) / len(raw_scores))

        if current_best > self.best_fitness:
            self.best_fitness = current_best
            best_idx = raw_scores.index(current_best)
            best_parent = evaluated_population[best_idx]
            self.best_model = clone_model(best_parent)
            if self.adaptive_mutation:
                self.mutation_rate = self.initial_mutation_rate
            if env is not None:
                env.on_best_model(self.best_model)
            if self.save_path:
                save_model(
                    self.best_model,
                    self.save_path,
                    best_score=self.best_fitness,
                    trainer_state={"generation": generation + 1, "mutation_rate": self.mutation_rate},
                    only_if_better=True,
                )
        elif self.adaptive_mutation:
            self.mutation_rate = min(self.mutation_rate * 1.35, self.max_mutation_rate)

        self.stats.record_iteration(
            generation,
            current_best,
            self.best_fitness,
            mean_fitness,
            mutation_rate=self.mutation_rate,
        )

        if self.verbose:
            print(f"Generation {generation}: Best Fitness = {current_best:.4f} (Mean = {mean_fitness:.4f})")

        should_halt = False
        for cb in self.callbacks:
            if cb.on_iteration_end(generation, self.best_fitness, mean_fitness, self):
                should_halt = True
        return current_best, mean_fitness, should_halt

    # ------------------------------------------------------------------
    # Frame-by-Frame Game Loop API ("Tu juego manda")
    # ------------------------------------------------------------------

    def select_action(
        self,
        state: np.ndarray | list[float],
        agent: int | None = None,
        deterministic: bool = True,
    ) -> int | list[int] | np.ndarray:
        """Choose an action for the active individual (or `agent=i` in simultaneous population mode)."""
        self._ensure_loop_initialized()
        self.generation_finished = False

        idx = self._current_individual if agent is None else int(agent)
        if not (0 <= idx < self.population_size):
            raise IndexError(f"agent index {idx} out of range [0, {self.population_size}).")

        self.stats.individual = idx + 1
        self.stats.observe_state(state)
        return self._adapters[idx].predict_action(
            state,
            deterministic=deterministic,
            action_mode=self.action_mode,
        )

    def reward(self, value: float, agent: int | None = None) -> None:
        """Add step reward for the active individual (or `agent=i`). Always cumulative per-step reward."""
        self._ensure_loop_initialized()
        val = float(value)
        if not math.isfinite(val):
            raise ValueError(f"Reward must be finite, got {value!r}.")
        idx = self._current_individual if agent is None else int(agent)
        if not (0 <= idx < self.population_size):
            raise IndexError(f"agent index {idx} out of range [0, {self.population_size}).")
        self._current_rewards[idx] += val

    def alive(self, entities: Sequence[Any]) -> Iterator[tuple[int, Any]]:
        """Yield `(index, entity)` for every individual in the population still playing the current generation."""
        self._ensure_loop_initialized()
        if len(entities) != self.population_size:
            raise ValueError(
                f"Expected {self.population_size} entities matching population_size, got {len(entities)}."
            )
        if self.generation_finished:
            self.generation_finished = False
        for idx, entity in enumerate(entities):
            if self._agent_alive[idx]:
                yield idx, entity

    def end_episode(
        self,
        agent: int | None = None,
        terminated: bool = True,
        truncated: bool = False,
    ) -> None:
        """Finish the current episode for an individual, advancing generations automatically when ready."""
        self._ensure_loop_initialized()
        idx = self._current_individual if agent is None else int(agent)
        if not (0 <= idx < self.population_size):
            raise IndexError(f"agent index {idx} out of range [0, {self.population_size}).")

        self._trial_scores[idx].append(self._current_rewards[idx])
        self._current_rewards[idx] = 0.0

        if agent is not None:
            if len(self._trial_scores[idx]) >= self.num_trials:
                self._agent_alive[idx] = False
            if all(not a for a in self._agent_alive):
                self._finish_loop_generation()
        else:
            if len(self._trial_scores[idx]) >= self.num_trials:
                self._current_individual += 1
            if self._current_individual >= self.population_size:
                self._finish_loop_generation()

    def _finish_loop_generation(self) -> None:
        raw_scores = [sum(scores) / len(scores) for scores in self._trial_scores]
        gen = self._current_generation
        self._record_generation_and_update(gen, self._population, raw_scores, env=None)
        self._evolve_population_in_place(self._population, raw_scores, gen)
        self._current_generation += 1
        self._reset_generation_buffers()
        self.generation_finished = True

    def draw(
        self,
        surface: Any,
        pos: tuple[int, int] = (10, 10),
        size: tuple[int, int] = (340, 220),
    ) -> None:
        """Draw live network activations, weights, and score curve onto a Pygame surface."""
        from ..Visualization.HUD_Renderer import draw_training_overlay

        active_model = None
        if self._population:
            active_model = self._population[min(self._current_individual, len(self._population) - 1)]
        elif self.best_model is not None:
            active_model = self.best_model
        draw_training_overlay(surface, active_model, self.stats, pos=pos, size=size)

    # ------------------------------------------------------------------
    # Classic Callable / Environment Batch Training API
    # ------------------------------------------------------------------

    def train_with_result(
        self,
        target: Callable[[Any], float] | IFitnessEnvironment | IEnvironment | None = None,
        batch_fitness_fn: Callable[[list[Any]], Sequence[float]] | None = None,
        stop_fn: Callable[[], bool] | None = None,
        on_generation_fn: Callable[[int], None] | None = None,
        on_best_fn: Callable[[Any], None] | None = None,
    ) -> TrainingResult:
        """Run neuroevolution against a fitness callable, batch callable, `IFitnessEnvironment`, or `IEnvironment`."""
        env = _coerce_fitness_env(
            target=target,
            batch_fitness_fn=batch_fitness_fn,
            stop_fn=stop_fn,
            on_generation_fn=on_generation_fn,
            on_best_fn=on_best_fn,
            action_mode=self.action_mode,
        )

        self._py_rng = random.Random(self.seed)
        self._np_rng = np.random.default_rng(self.seed)
        self.best_fitness = float("-inf")
        self.best_model = None
        self.mutation_rate = self.initial_mutation_rate
        self._current_generation = 0

        population = self._init_population_list()
        self._scratch_population = [self._build_individual() for _ in range(self.population_size)]
        self._population = population

        self.stats.reset()
        self.stats.population_size = self.population_size
        self.stats.mutation_rate = self.mutation_rate

        history: list[float] = []
        stopped_early = False
        completed_gens = 0

        for cb in self.callbacks:
            cb.on_training_start(self)

        for generation in range(self.generations):
            if env.should_stop():
                stopped_early = True
                break
            env.on_generation_start(generation)

            gen_seed = None if self.seed is None else int(self.seed) + generation * 1000
            evaluated_population, raw_scores = evaluate_population(
                self._population,
                env,
                num_trials=self.num_trials,
                num_workers=self.num_workers,
                generation_seed=gen_seed,
            )
            if not raw_scores or env.should_stop():
                stopped_early = True
                break

            completed_gens = generation + 1
            current_best, _, should_halt = self._record_generation_and_update(
                generation,
                evaluated_population,
                raw_scores,
                env=env,
            )
            history.append(current_best)

            if should_halt or env.should_stop():
                stopped_early = True
                break

            self._evolve_population_in_place(evaluated_population, raw_scores, generation)

        if self.save_path and self.best_model is not None and completed_gens > 0:
            save_model(
                self.best_model,
                self.save_path,
                best_score=self.best_fitness,
                trainer_state={"generation": completed_gens, "mutation_rate": self.mutation_rate},
                only_if_better=True,
            )

        result = TrainingResult(
            best_model=self.best_model,
            best_score=self.best_fitness,
            history=history,
            iterations_completed=completed_gens,
            stopped_early=stopped_early,
        )
        self.last_result = result
        for cb in self.callbacks:
            cb.on_training_end(result, self)
        return result

    def train(
        self,
        target: Callable[[Any], float] | IFitnessEnvironment | IEnvironment | None = None,
        batch_fitness_fn: Callable[[list[Any]], Sequence[float]] | None = None,
        stop_fn: Callable[[], bool] | None = None,
        on_generation_fn: Callable[[int], None] | None = None,
        on_best_fn: Callable[[Any], None] | None = None,
    ) -> Any:
        return self.train_with_result(
            target=target,
            batch_fitness_fn=batch_fitness_fn,
            stop_fn=stop_fn,
            on_generation_fn=on_generation_fn,
            on_best_fn=on_best_fn,
        ).best_model


def genetic_algorithm(
    target: Callable[[Any], float] | IFitnessEnvironment | IEnvironment | None = None,
    type_model: str = "Pytorch",
    input_size: int = 6,
    output_size: int = 2,
    generations: int = 100,
    population_size: int = 20,
    mutation_rate: float = 0.05,
    mutation_strength: float = 0.1,
    elitism: int = 2,
    num_trials: int = 1,
    hidden_sizes: Sequence[int] | None = None,
    activation: str = "relu",
    output_activation: str | None = None,
    record_activations: bool = True,
    adaptive_mutation: bool = True,
    diversity_interval: int = 0,
    selection_method: str = "tournament",
    tournament_size: int = 3,
    seed: int | None = None,
    save_path: str | None = None,
    verbose: bool = True,
    batch_fitness_fn: Callable[[list[Any]], Sequence[float]] | None = None,
    stop_fn: Callable[[], bool] | None = None,
    on_generation_fn: Callable[[int], None] | None = None,
    on_best_fn: Callable[[Any], None] | None = None,
) -> Any:
    """Functional neuroevolution entry point accepting any fitness callable, batch callable, or environment."""
    trainer = GeneticTrainer(
        input_size=input_size,
        output_size=output_size,
        type_model=type_model,
        hidden_sizes=hidden_sizes,
        activation=activation,
        output_activation=output_activation,
        record_activations=record_activations,
        generations=generations,
        population_size=population_size,
        mutation_rate=mutation_rate,
        mutation_strength=mutation_strength,
        elitism=elitism,
        num_trials=num_trials,
        adaptive_mutation=adaptive_mutation,
        diversity_interval=diversity_interval,
        selection_method=selection_method,
        tournament_size=tournament_size,
        seed=seed,
        save_path=save_path,
        verbose=verbose,
    )
    return trainer.train(
        target=target,
        batch_fitness_fn=batch_fitness_fn,
        stop_fn=stop_fn,
        on_generation_fn=on_generation_fn,
        on_best_fn=on_best_fn,
    )
