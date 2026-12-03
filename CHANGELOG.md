# Changelog

## [2.0.1] - 2026-12-03

### Fixed
- **`load_model()` ZIP `.pth` routing**: Aligned `load_model()` with `inspect_checkpoint()` so ZIP archives without `manifest.json` are only routed to `_load_legacy_npz()` when they contain `.npy` entries, allowing modern PyTorch ZIP `.pth` checkpoints (saved via `torch.save(...)`) to fall through to `_load_legacy_pth()` with `weights_only=True`.

## [2.0.0] - 2026-12-01

### Added
- **Frame-by-Frame Game Loop API** (`select_action`, `reward`, `end_episode`, `alive`, `generation_finished`) on both `GeneticTrainer` and `QLearningTrainer`, allowing existing Pygame/Python loops to integrate AI in under 10 lines without refactoring control flow.
- **Unified Pickle-Free `.pyforge` Checkpoint Format** (`manifest.json` + `.npy` tensors via ZIP archive with `allow_pickle=False`), atomic writes (`os.replace`), `only_if_better` protection against overwriting better champions, and `inspect_checkpoint()`.
- **Full TensorFlow Parity**: `SimpleNN_Tensorflow` now matches PyTorch activations (`leaky_relu` slope `0.01`, `elu` alpha `1.0`, `output_activation`), and `DQNAgent` / `QLearningTrainer` support real TensorFlow training via `tf.GradientTape`.
- **Action Modes**: `discrete` (including single-neuron `output_size=1` threshold/sigmoid support), `multi_binary`, and `continuous` (with optional `action_bounds`).
- **Observability & Pygame HUD**: `trainer.stats` (`TrainingStats` with history, sanity warnings, and `export_csv`) and `trainer.draw(surface)` live network & score overlay.
- **Reproducibility & Interop**: `seed` support across models/trainers, `resume_from` checkpoint continuation, `GymnasiumEnvironment` adapter, `terminated` vs `truncated` separation, `tournament`/`rank`/`roulette` selection, `py.typed` marker, CI workflow, and 3 Pygame examples (`examples/flappy_bird.py`, `examples/snake.py`, `examples/pong.py`).

### Fixed
- All 43 bugs identified in the v1.1.0 external audit (`B01`–`B43`) plus 7 additional issues (duplicate `fc*` keys in `state_dict()`, partial GA generation on stop, `crossover` losing activations, odd-offspring parent pool, Windows `np.load` handle leaks, unvalidated `DQNAgent` hyperparameters, and silent population clamping).

### Removed (Breaking Changes — see `MIGRATION.md`)
- Legacy `AIHandler`, `AILoader`, `AIModelLoadResult`, `GameFitnessBridge`, `create_Trainer_from_game_config`, `save_genetic_model`/`load_genetic_model`, `save_qlearning_model`/`load_qlearning_model`, `get_active_qlearning_trainer`, `env.game.models` injection, `fc1`/`fc2`/`fc3` submodule aliases, and legacy config keys (`try_for_ai`, `generation_value`, `population_value`).
