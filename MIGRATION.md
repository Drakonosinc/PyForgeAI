# Migrating from PyForgeAI 1.x to 2.0.0

PyForgeAI 2.0 removes legacy 1.x compatibility hacks so errors surface immediately and the API stays minimal.

## Removed Symbols & Replacements

| 1.x Symbol / Pattern | 2.0 Replacement |
|---|---|
| `AIHandler` | `AIController` |
| `AILoader` / `AIModelLoadResult` | `load_model(path)` or `factory.create_Controller(model=path)` |
| `GameFitnessBridge` | `FunctionalFitnessEnvironment` (or use the frame-by-frame loop API) |
| `save_genetic_model` / `save_qlearning_model` | `save_model(model, path, best_score=...)` |
| `load_genetic_model` / `load_qlearning_model` | `load_model(path)` |
| `get_active_qlearning_trainer()` | Keep a reference to your `trainer` and call `trainer.select_action(...)` / `trainer.reward(...)` / `trainer.end_episode()` |
| `factory.create_Trainer_from_game_config(...)` | `factory.create_GeneticTrainer(...)` or `factory.create_QLearningTrainer(...)` |
| `try_for_ai`, `generation_value`, `population_value` | `num_trials`, `generations`, `population_size` |
| `step_qlearning(..., use_reward_delta=True)` default | Default is now `use_reward_delta=False` (per-step reward). Pass `use_reward_delta=True` explicitly if passing cumulative score. |
| `wrap_model(unknown)` returning `MockAdapter` | Raises `TypeError`. Use `MockAdapter(...)` or `factory.create_MockAdapter(...)` explicitly. |
| `model.fc1` / `model.fc2` / `model.fc3` | `model.hidden_layers[i]` and `model.output_layer` |
| `torch>=2.0.0` | `torch>=2.6.0` (strict `weights_only=True` for legacy `.pth`, unified `.pyforge` ZIP+NPY archive by default) |
