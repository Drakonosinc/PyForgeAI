from __future__ import annotations

import difflib
from typing import Any

from .Adapters import MockAdapter, wrap_model
from .AI_Controller import AIController
from .Interfaces import IAIModel
from .Models import build_model
from .Trainers import DQNAgent, GeneticTrainer, QLearningTrainer

_MODEL_KEYS = frozenset({
    "type_model",
    "input_size",
    "output_size",
    "hidden_sizes",
    "activation",
    "output_activation",
    "record_activations",
    "seed",
})

_ADAPTER_KEYS = frozenset({
    "model",
    "output_size",
    "fixed_output",
    "use_mock",
    "seed",
})

_GENETIC_KEYS = frozenset({
    "input_size",
    "output_size",
    "type_model",
    "hidden_sizes",
    "activation",
    "output_activation",
    "record_activations",
    "generations",
    "population_size",
    "mutation_rate",
    "mutation_strength",
    "strong_mutation_rate",
    "max_mutation_rate",
    "elitism",
    "num_trials",
    "adaptive_mutation",
    "diversity_interval",
    "diversity_ratio",
    "selection_method",
    "tournament_size",
    "action_mode",
    "seed",
    "resume_from",
    "num_workers",
    "save_path",
    "callbacks",
    "verbose",
})

_DQN_AGENT_KEYS = frozenset({
    "type_model",
    "state_size",
    "input_size",
    "action_size",
    "output_size",
    "lr",
    "gamma",
    "epsilon_start",
    "epsilon_end",
    "epsilon_decay",
    "memory_size",
    "batch_size",
    "target_update",
    "hidden_sizes",
    "activation",
    "output_activation",
    "record_activations",
    "double_dqn",
    "loss_type",
    "grad_clip",
    "device",
    "epsilon_decay_mode",
    "seed",
})

_QLEARNING_KEYS = frozenset({
    "env",
    "type_model",
    "input_size",
    "output_size",
    "episodes",
    "lr",
    "gamma",
    "epsilon_start",
    "epsilon_end",
    "epsilon_decay",
    "memory_size",
    "batch_size",
    "target_update",
    "hidden_sizes",
    "activation",
    "output_activation",
    "record_activations",
    "double_dqn",
    "loss_type",
    "grad_clip",
    "device",
    "epsilon_decay_mode",
    "seed",
    "resume_from",
    "greedy_eval_episodes",
    "save_path",
    "callbacks",
    "verbose",
    "stop_fn",
    "on_episode_fn",
})

_CONTROLLER_KEYS = frozenset({
    "model",
    "state_provider",
    "action_dispatcher",
    "default_backend",
    "type_model",
    "action_mode",
})

_ALL_FACTORY_KEYS = (
    _MODEL_KEYS
    | _ADAPTER_KEYS
    | _GENETIC_KEYS
    | _DQN_AGENT_KEYS
    | _QLEARNING_KEYS
    | _CONTROLLER_KEYS
)


def _validate_keys(keys: set[str], allowed: frozenset[str], context: str) -> None:
    unknown = sorted(k for k in keys if k not in allowed)
    if not unknown:
        return
    suggestions = []
    for key in unknown:
        matches = difflib.get_close_matches(key, sorted(allowed), n=1, cutoff=0.5)
        if matches:
            suggestions.append(f"'{key}' (did you mean '{matches[0]}'?)")
        else:
            suggestions.append(f"'{key}'")
    raise ValueError(
        f"Unknown configuration key(s) for {context}: {', '.join(suggestions)}. "
        f"Valid keys: {sorted(allowed)}."
    )


class AIFactory:
    """Centralized factory for creating validated models, adapters, trainers, and controllers."""

    def __init__(self, defaults: dict[str, Any] | None = None) -> None:
        if defaults:
            _validate_keys(set(defaults.keys()), _ALL_FACTORY_KEYS, "AIFactory(defaults)")
        self.defaults = dict(defaults) if defaults else {}

    def _merge(
        self,
        config: dict[str, Any] | None,
        kwargs: dict[str, Any],
        allowed: frozenset[str],
        context: str,
    ) -> dict[str, Any]:
        explicit_keys: set[str] = set()
        if config:
            explicit_keys.update(config.keys())
        if kwargs:
            explicit_keys.update(kwargs.keys())
        _validate_keys(explicit_keys, allowed, context)

        merged = {k: v for k, v in self.defaults.items() if k in allowed}
        if config:
            merged.update(config)
        if kwargs:
            merged.update(kwargs)
        return merged

    def create_Model(self, config: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        cfg = self._merge(config, kwargs, _MODEL_KEYS, "AIFactory.create_Model")
        return build_model(
            type_model=cfg.get("type_model", "Pytorch"),
            input_size=int(cfg.get("input_size", 6)),
            output_size=int(cfg.get("output_size", 2)),
            hidden_sizes=cfg.get("hidden_sizes", [128]),
            activation=cfg.get("activation", "relu"),
            record_activations=bool(cfg.get("record_activations", True)),
            output_activation=cfg.get("output_activation"),
            seed=cfg.get("seed"),
        )

    def create_MockAdapter(
        self,
        output_size: int = 2,
        fixed_output: list[float] | None = None,
        seed: int | None = None,
    ) -> MockAdapter:
        """Explicitly construct a MockAdapter for testing game loops without a neural network."""
        return MockAdapter(output_size=output_size, fixed_output=fixed_output, seed=seed)

    def create_Adapter(
        self,
        model: Any = None,
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> IAIModel:
        cfg = self._merge(config, kwargs, _ADAPTER_KEYS, "AIFactory.create_Adapter")
        if model is None and "model" in cfg:
            model = cfg["model"]
        if model is None:
            if bool(cfg.get("use_mock", False)):
                return MockAdapter(
                    output_size=int(cfg.get("output_size", 2)),
                    fixed_output=cfg.get("fixed_output"),
                    seed=cfg.get("seed"),
                )
            raise ValueError(
                "create_Adapter() requires a valid PyTorch, TensorFlow, or IAIModel instance. "
                "Pass `use_mock=True` or call `create_MockAdapter()` explicitly if you want a mock."
            )
        return wrap_model(model)

    def create_GeneticTrainer(self, config: dict[str, Any] | None = None, **kwargs: Any) -> GeneticTrainer:
        cfg = self._merge(config, kwargs, _GENETIC_KEYS, "AIFactory.create_GeneticTrainer")
        return GeneticTrainer(
            input_size=int(cfg.get("input_size", 6)),
            output_size=int(cfg.get("output_size", 2)),
            type_model=cfg.get("type_model", "Pytorch"),
            hidden_sizes=cfg.get("hidden_sizes", [128]),
            activation=cfg.get("activation", "relu"),
            output_activation=cfg.get("output_activation"),
            record_activations=bool(cfg.get("record_activations", True)),
            generations=int(cfg.get("generations", 100)),
            population_size=int(cfg.get("population_size", 20)),
            mutation_rate=float(cfg.get("mutation_rate", 0.05)),
            mutation_strength=float(cfg.get("mutation_strength", 0.1)),
            strong_mutation_rate=float(cfg.get("strong_mutation_rate", 0.0)),
            max_mutation_rate=cfg.get("max_mutation_rate"),
            elitism=int(cfg.get("elitism", 2)),
            num_trials=int(cfg.get("num_trials", 1)),
            adaptive_mutation=bool(cfg.get("adaptive_mutation", True)),
            diversity_interval=int(cfg.get("diversity_interval", 0)),
            diversity_ratio=float(cfg.get("diversity_ratio", 0.2)),
            selection_method=cfg.get("selection_method", "tournament"),
            tournament_size=int(cfg.get("tournament_size", 3)),
            action_mode=cfg.get("action_mode", "discrete"),
            seed=cfg.get("seed"),
            resume_from=cfg.get("resume_from"),
            num_workers=int(cfg.get("num_workers", 1)),
            save_path=cfg.get("save_path"),
            callbacks=cfg.get("callbacks"),
            verbose=bool(cfg.get("verbose", True)),
        )

    def create_QLearningTrainer(self, config: dict[str, Any] | None = None, **kwargs: Any) -> QLearningTrainer:
        cfg = self._merge(config, kwargs, _QLEARNING_KEYS, "AIFactory.create_QLearningTrainer")
        return QLearningTrainer(
            env=cfg.get("env"),
            type_model=cfg.get("type_model", "Pytorch"),
            input_size=cfg.get("input_size"),
            output_size=cfg.get("output_size"),
            episodes=int(cfg.get("episodes", 500)),
            lr=float(cfg.get("lr", 1e-3)),
            gamma=float(cfg.get("gamma", 0.99)),
            epsilon_start=float(cfg.get("epsilon_start", 1.0)),
            epsilon_end=float(cfg.get("epsilon_end", 0.01)),
            epsilon_decay=float(cfg.get("epsilon_decay", 0.995)),
            memory_size=int(cfg.get("memory_size", 10000)),
            batch_size=int(cfg.get("batch_size", 32)),
            target_update=int(cfg.get("target_update", 100)),
            hidden_sizes=cfg.get("hidden_sizes", [128]),
            activation=cfg.get("activation", "relu"),
            output_activation=cfg.get("output_activation"),
            record_activations=bool(cfg.get("record_activations", True)),
            double_dqn=bool(cfg.get("double_dqn", True)),
            loss_type=cfg.get("loss_type", "mse"),
            grad_clip=cfg.get("grad_clip", 1.0),
            device=cfg.get("device"),
            epsilon_decay_mode=cfg.get("epsilon_decay_mode", "episode"),
            seed=cfg.get("seed"),
            resume_from=cfg.get("resume_from"),
            greedy_eval_episodes=int(cfg.get("greedy_eval_episodes", 0)),
            save_path=cfg.get("save_path"),
            callbacks=cfg.get("callbacks"),
            verbose=bool(cfg.get("verbose", True)),
            stop_fn=cfg.get("stop_fn"),
            on_episode_fn=cfg.get("on_episode_fn"),
        )

    def create_DQNAgent(self, config: dict[str, Any] | None = None, **kwargs: Any) -> DQNAgent:
        cfg = self._merge(config, kwargs, _DQN_AGENT_KEYS, "AIFactory.create_DQNAgent")
        return DQNAgent(
            type_model=cfg.get("type_model", "Pytorch"),
            state_size=int(cfg.get("state_size", cfg.get("input_size", 6))),
            action_size=int(cfg.get("action_size", cfg.get("output_size", 2))),
            lr=float(cfg.get("lr", 1e-3)),
            gamma=float(cfg.get("gamma", 0.99)),
            epsilon_start=float(cfg.get("epsilon_start", 1.0)),
            epsilon_end=float(cfg.get("epsilon_end", 0.01)),
            epsilon_decay=float(cfg.get("epsilon_decay", 0.995)),
            memory_size=int(cfg.get("memory_size", 10000)),
            batch_size=int(cfg.get("batch_size", 32)),
            target_update=int(cfg.get("target_update", 100)),
            hidden_sizes=cfg.get("hidden_sizes", [128]),
            activation=cfg.get("activation", "relu"),
            output_activation=cfg.get("output_activation"),
            record_activations=bool(cfg.get("record_activations", True)),
            double_dqn=bool(cfg.get("double_dqn", True)),
            loss_type=cfg.get("loss_type", "mse"),
            grad_clip=cfg.get("grad_clip", 1.0),
            device=cfg.get("device"),
            epsilon_decay_mode=cfg.get("epsilon_decay_mode", "episode"),
            seed=cfg.get("seed"),
        )

    def create_Controller(
        self,
        model: Any = None,
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AIController:
        cfg = self._merge(config, kwargs, _CONTROLLER_KEYS, "AIFactory.create_Controller")
        resolved_model = model if model is not None else cfg.get("model")
        return AIController(
            model=resolved_model,
            state_provider=cfg.get("state_provider"),
            action_dispatcher=cfg.get("action_dispatcher"),
            default_backend=cfg.get("default_backend", cfg.get("type_model")),
            action_mode=cfg.get("action_mode", "discrete"),
        )
