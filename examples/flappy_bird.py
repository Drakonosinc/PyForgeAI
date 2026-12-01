"""
Flappy Bird — Simultaneous Population Neuroevolution with PyForgeAI 2.0
---------------------------------------------------------------------
Demonstrates connecting an entire population of birds to a standard Pygame loop
in under 10 lines of AI code using `trainer.alive(birds)`, `select_action`,
`reward`, `end_episode`, and `trainer.draw`.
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

WIDTH, HEIGHT = 480, 640
GRAVITY = 0.45
JUMP_VEL = -7.5
PIPE_GAP = 150
PIPE_SPEED = 3.5


class Bird:
    def __init__(self) -> None:
        self.x = 110.0
        self.y = HEIGHT * 0.5
        self.vel = 0.0
        self.dead = False

    def jump(self) -> None:
        self.vel = JUMP_VEL

    def update(self, pipe_x: float, gap_y: float) -> None:
        self.vel += GRAVITY
        self.y += self.vel
        if self.y < 0 or self.y > HEIGHT:
            self.dead = True
        if abs(self.x - pipe_x) < 26 and abs(self.y - gap_y) > PIPE_GAP * 0.5:
            self.dead = True

    def state(self, pipe_x: float, gap_y: float) -> list[float]:
        return [
            self.y / HEIGHT,
            self.vel / 12.0,
            (pipe_x - self.x) / WIDTH,
            (gap_y - self.y) / HEIGHT,
        ]


def run_game(headless: bool = False, max_frames: int = 180) -> None:
    if headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    screen = pygame.Surface((WIDTH, HEIGHT)) if headless else pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()
    rng = random.Random(42)

    # --- PyForgeAI setup (4 lines) ---
    factory = AIFactory({"input_size": 4, "output_size": 2, "hidden_sizes": [16, 16]})
    trainer = factory.create_GeneticTrainer(population_size=12, seed=42, verbose=False)
    birds = [Bird() for _ in range(trainer.population_size)]

    pipe_x = float(WIDTH)
    gap_y = float(rng.randint(150, HEIGHT - 150))

    for _ in range(max_frames if headless else 1_000_000):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

        pipe_x -= PIPE_SPEED
        if pipe_x < -40:
            pipe_x = float(WIDTH)
            gap_y = float(rng.randint(150, HEIGHT - 150))

        # --- PyForgeAI simultaneous frame-by-frame loop (6 lines) ---
        for i, bird in trainer.alive(birds):
            if trainer.select_action(bird.state(pipe_x, gap_y), agent=i) == 1:
                bird.jump()
            bird.update(pipe_x, gap_y)
            trainer.reward(-1.0 if bird.dead else 0.1, agent=i)
            if bird.dead:
                trainer.end_episode(agent=i)
        if trainer.generation_finished:
            birds = [Bird() for _ in range(trainer.population_size)]
            pipe_x = float(WIDTH)

        screen.fill((22, 28, 40))
        pygame.draw.rect(screen, (60, 190, 110), (int(pipe_x - 20), 0, 40, int(gap_y - PIPE_GAP * 0.5)))
        pygame.draw.rect(screen, (60, 190, 110), (int(pipe_x - 20), int(gap_y + PIPE_GAP * 0.5), 40, HEIGHT))
        for bird in birds:
            if not bird.dead:
                pygame.draw.circle(screen, (250, 215, 70), (int(bird.x), int(bird.y)), 10)
        trainer.draw(screen, (10, 10))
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
