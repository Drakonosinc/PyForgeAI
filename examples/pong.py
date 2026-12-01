"""
Pong — Frame-by-Frame Paddle Intercept with PyForgeAI 2.0
--------------------------------------------------------
Demonstrates training a Pong paddle directly inside a standard Pygame loop
without wrapping the game inside a fitness callback.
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

WIDTH, HEIGHT = 480, 360


class PongGame:
    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self.reset()

    def reset(self) -> None:
        self.paddle_y = HEIGHT * 0.5
        self.ball_x = WIDTH * 0.7
        self.ball_y = float(self.rng.randint(60, HEIGHT - 60))
        self.vx = -4.0
        self.vy = self.rng.choice([-3.0, 3.0])
        self.done = False

    def state(self) -> list[float]:
        return [
            self.paddle_y / HEIGHT,
            self.ball_x / WIDTH,
            self.ball_y / HEIGHT,
            (self.ball_y - self.paddle_y) / HEIGHT,
        ]

    def update(self, action: int) -> float:
        if action == 0:
            self.paddle_y = max(30.0, self.paddle_y - 5.0)
        elif action == 2:
            self.paddle_y = min(HEIGHT - 30.0, self.paddle_y + 5.0)

        self.ball_x += self.vx
        self.ball_y += self.vy
        if self.ball_y <= 8 or self.ball_y >= HEIGHT - 8:
            self.vy *= -1.0

        reward = -abs(self.ball_y - self.paddle_y) / HEIGHT * 0.1
        if self.ball_x <= 24:
            if abs(self.ball_y - self.paddle_y) <= 36:
                self.vx = abs(self.vx)
                reward += 2.0
            else:
                self.done = True
                return -2.0
        if self.ball_x >= WIDTH - 8:
            self.vx = -abs(self.vx)
        return reward


def run_game(headless: bool = False, max_frames: int = 180) -> None:
    if headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    screen = pygame.Surface((WIDTH, HEIGHT)) if headless else pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()
    game = PongGame()

    # --- PyForgeAI setup & loop (8 lines) ---
    factory = AIFactory({"input_size": 4, "output_size": 3, "hidden_sizes": [16, 16]})
    trainer = factory.create_QLearningTrainer(batch_size=16, memory_size=1000, seed=42, verbose=False)

    for _ in range(max_frames if headless else 1_000_000):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

        action = trainer.select_action(game.state())
        trainer.reward(game.update(action))
        if game.done:
            trainer.end_episode()
            game.reset()

        screen.fill((15, 18, 26))
        pygame.draw.rect(screen, (240, 240, 245), (16, int(game.paddle_y - 30), 8, 60))
        pygame.draw.circle(screen, (90, 210, 250), (int(game.ball_x), int(game.ball_y)), 7)
        trainer.draw(screen, (10, 10), size=(260, 170))
        if not headless:
            pygame.display.flip()
            clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=180)
    args = parser.parse_args()
    run_game(headless=args.headless, max_frames=args.frames)
