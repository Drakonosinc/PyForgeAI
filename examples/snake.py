"""
Snake — Single-Agent Frame-by-Frame AI Loop with PyForgeAI 2.0
--------------------------------------------------------------
Shows that switching between GeneticTrainer and QLearningTrainer takes a single
line while keeping your Pygame loop untouched.
"""

from __future__ import annotations

import argparse
import os
import random
import sys

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import pygame
from pyforgeai import AIFactory

GRID = 16
CELL = 24
SIZE = GRID * CELL
DIRS = [(0, -1), (1, 0), (0, 1), (-1, 0)]


class SnakeGame:
    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self.reset()

    def reset(self) -> None:
        self.body = [(GRID // 2, GRID // 2)]
        self.dir_idx = 1
        self.food = self._spawn_food()
        self.steps_without_food = 0
        self.dead = False

    def _spawn_food(self) -> tuple[int, int]:
        return (self.rng.randrange(GRID), self.rng.randrange(GRID))

    def state(self) -> list[float]:
        hx, hy = self.body[0]
        fx, fy = self.food
        return [
            (fx - hx) / GRID,
            (fy - hy) / GRID,
            float(hx <= 0 or hx >= GRID - 1),
            float(hy <= 0 or hy >= GRID - 1),
            float(self.dir_idx) / 3.0,
        ]

    def step(self, action: int) -> float:
        if action == 1:
            self.dir_idx = (self.dir_idx - 1) % 4
        elif action == 2:
            self.dir_idx = (self.dir_idx + 1) % 4
        dx, dy = DIRS[self.dir_idx]
        nx, ny = self.body[0][0] + dx, self.body[0][1] + dy
        self.steps_without_food += 1
        if nx < 0 or nx >= GRID or ny < 0 or ny >= GRID or (nx, ny) in self.body or self.steps_without_food > 80:
            self.dead = True
            return -1.0
        self.body.insert(0, (nx, ny))
        if (nx, ny) == self.food:
            self.food = self._spawn_food()
            self.steps_without_food = 0
            return 2.0
        self.body.pop()
        return 0.01


def run_game(algo: str = "genetic", headless: bool = False, max_frames: int = 180) -> None:
    if headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    screen = pygame.Surface((SIZE, SIZE)) if headless else pygame.display.set_mode((SIZE, SIZE))
    clock = pygame.time.Clock()
    game = SnakeGame()

    # --- PyForgeAI setup (1-line trainer swap) ---
    factory = AIFactory({"input_size": 5, "output_size": 3, "hidden_sizes": [16, 16]})
    trainer = (
        factory.create_GeneticTrainer(population_size=10, seed=42, verbose=False)
        if algo == "genetic"
        else factory.create_QLearningTrainer(batch_size=16, memory_size=500, seed=42, verbose=False)
    )

    for _ in range(max_frames if headless else 1_000_000):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

        # --- PyForgeAI frame-by-frame loop (6 lines) ---
        action = trainer.select_action(game.state())
        step_reward = game.step(action)
        trainer.reward(step_reward)
        if game.dead:
            trainer.end_episode()
            game.reset()

        screen.fill((18, 22, 30))
        pygame.draw.rect(screen, (230, 80, 90), (game.food[0] * CELL, game.food[1] * CELL, CELL - 2, CELL - 2))
        for bx, by in game.body:
            pygame.draw.rect(screen, (90, 220, 140), (bx * CELL, by * CELL, CELL - 2, CELL - 2))
        trainer.draw(screen, (8, 8), size=(260, 170))
        if not headless:
            pygame.display.flip()
            clock.tick(15)

    pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["genetic", "dqn"], default="genetic")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=180)
    args = parser.parse_args()
    run_game(algo=args.algo, headless=args.headless, max_frames=args.frames)
