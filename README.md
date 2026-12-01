# PyForgeAI 2.0

[![Ask DeepWiki](https://img.shields.io/badge/Ask-DeepWiki-4B32C3?logo=read-the-docs&logoColor=white)](https://deepwiki.com/Drakonosinc/PyForgeAI)
[![PyPI version](https://img.shields.io/pypi/v/pyforgeai-engine.svg)](https://pypi.org/project/pyforgeai-engine/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.6+](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**PyForgeAI** is a game AI library for Python and Pygame built around one idea: **your game keeps its own loop**. Connect Neuroevolution (`GeneticTrainer`) or Deep Q-Learning (`QLearningTrainer`) in under 10 lines with zero refactoring, live network visualization, and unified pickle-free `.pyforge` checkpoints compatible across **PyTorch** and **TensorFlow**.

---

## Features

- **Frame-by-Frame Integration (`select_action`, `reward`, `end_episode`)**:
  - Works identically for `GeneticTrainer` and `QLearningTrainer` without wrapping your game inside a callback.
  - Supports **simultaneous populations** (`for i, bird in trainer.alive(birds): ...`) out of the box.
- **Unified Multi-Backend Support (PyTorch & TensorFlow Parity)**:
  - `SimpleNN_Pytorch` and `SimpleNN_Tensorflow` share identical layer semantics and activations (`relu`, `tanh`, `sigmoid`, `leaky_relu` with slope `0.01`, `elu` with alpha `1.0`) and optional `output_activation`.
  - Both `GeneticTrainer` and `QLearningTrainer` (`DQNAgent` with `tf.GradientTape`) run natively on either backend.
- **Pickle-Free `.pyforge` Checkpoints**:
  - Single ZIP+NPY archive storing architecture, activations, weights, score, and trainer state (`save_model` / `load_model`).
  - Atomic writes (`os.replace`), `only_if_better` protection against overwriting stronger champions, strict shape checking, and seamless cross-backend loading.
- **Action Modes & Environments**:
  - Discrete (including single-neuron `output_size=1` threshold/sigmoid), `multi_binary`, and `continuous` (with `action_bounds`).
  - Built-in `TargetSeekEnvironment`, `CallbackRLEnvironment`, `FunctionalFitnessEnvironment`, and `GymnasiumEnvironment` (`terminated` vs `truncated` separated).
- **Live Observability (`trainer.stats` & `trainer.draw`)**:
  - Real-time Pygame HUD rendering live node activations, weight connections, score history, and diagnostic warnings (unnormalized inputs, constant reward, stagnation), plus `trainer.stats.export_csv(path)`.

---

## Installation

```bash
pip install -e .
```

With optional extras:
```bash
pip install -e ".[tensorflow,pygame,gymnasium]"
```

---

## Quickstart: Your Game Keeps Its Loop

```python
from pyforgeai import AIFactory

factory = AIFactory({"input_size": 4, "output_size": 2, "hidden_sizes": [16, 16]})
trainer = factory.create_GeneticTrainer(population_size=50, save_path="bird.pyforge")
# Swap to Deep Q-Learning with a single line:
# trainer = factory.create_QLearningTrainer(save_path="bird.pyforge")

while running:
    state = [bird.y, bird.vel, pipe.dist, pipe.gap_y]
    if trainer.select_action(state) == 1:
        bird.jump()
    game.update()
    trainer.reward(0.1)
    if bird.dead:
        trainer.end_episode()
        game.reset()
    game.draw(screen)
    trainer.draw(screen, (10, 10))  # optional live network + score HUD
```

### Simultaneous Population

```python
birds = [Bird() for _ in range(trainer.population_size)]
for i, bird in trainer.alive(birds):
    if trainer.select_action(bird.state(), agent=i) == 1:
        bird.jump()
    bird.update()
    trainer.reward(0.1, agent=i)
    if bird.dead:
        trainer.end_episode(agent=i)
if trainer.generation_finished:
    birds = [Bird() for _ in range(trainer.population_size)]
```

### Inference From Saved Model

```python
controller = factory.create_Controller(model="bird.pyforge")
action = controller.select_action(state)
```

---

## Examples, Demo & Tests

Run the showcase demo:
```bash
python demo_ai_training.py
```

Run the Pygame examples (pass `--headless --frames 180` for automated headless runs):
```bash
python examples/flappy_bird.py
python examples/snake.py --algo dqn
python examples/pong.py
```

Run the test suite:
```bash
python -m unittest discover -s tests -v
```

---

## License

MIT License — see [LICENSE](LICENSE).
