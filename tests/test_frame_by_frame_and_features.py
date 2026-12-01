import importlib.util
import os
import sys
import tempfile
import unittest
import numpy as np

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from pyforgeai import (
    AIFactory,
    GeneticTrainer,
    GymnasiumEnvironment,
    PyTorchAdapter,
    QLearningTrainer,
    SimpleNN_Pytorch,
    TargetSeekEnvironment,
    inspect_checkpoint,
)

HAS_PYGAME = importlib.util.find_spec("pygame") is not None
HAS_GYMNASIUM = importlib.util.find_spec("gymnasium") is not None


class TestFrameByFrameAndFeatures(unittest.TestCase):
    def test_genetic_sequential_and_simultaneous_loop_api(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt = os.path.join(tmp_dir, "bird.pyforge")
            factory = AIFactory({"input_size": 4, "output_size": 2, "hidden_sizes": [8]})
            trainer = factory.create_GeneticTrainer(population_size=4, save_path=ckpt, seed=7, verbose=False)

            # Simultaneous population over 2 generations
            for _ in range(2):
                birds = [{"alive": True, "steps": 0} for _ in range(trainer.population_size)]
                while True:
                    for i, b in trainer.alive(birds):
                        act = trainer.select_action([0.1, 0.2, 0.3, 0.4], agent=i)
                        self.assertIn(act, (0, 1))
                        b["steps"] += 1
                        trainer.reward(0.5, agent=i)
                        if b["steps"] >= 3:
                            trainer.end_episode(agent=i)
                    if trainer.generation_finished:
                        break

            self.assertEqual(trainer.stats.iteration, 1)
            self.assertTrue(os.path.exists(ckpt))

            # Controller loads directly from saved file with zero size repetition
            controller = factory.create_Controller(model=ckpt)
            action = controller.select_action([0.1, 0.2, 0.3, 0.4])
            self.assertIn(action, (0, 1))

            # Resume training from saved checkpoint
            resumed = factory.create_GeneticTrainer(population_size=4, resume_from=ckpt, generations=2, seed=8, verbose=False)
            res = resumed.train_with_result(TargetSeekEnvironment(max_steps=15, seed=8))
            self.assertGreaterEqual(res.best_score, float("-inf"))

    def test_qlearning_frame_by_frame_loop_api_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt = os.path.join(tmp_dir, "dqn.pyforge")
            factory = AIFactory({"input_size": 4, "output_size": 3, "hidden_sizes": [12]})
            trainer = factory.create_QLearningTrainer(
                batch_size=4,
                memory_size=50,
                save_path=ckpt,
                seed=11,
                verbose=False,
            )

            env = TargetSeekEnvironment(max_steps=10, seed=11)
            for ep in range(3):
                obs = env.reset()
                done = False
                while not done:
                    act = trainer.select_action(obs)
                    obs, r, term, trunc, _ = env.step(act)
                    trainer.reward(r if ep == 0 else r + 10.0)  # Improve each episode so best checkpoint updates
                    done = term or trunc
                trainer.end_episode(terminated=term, truncated=trunc, next_state=obs)

            self.assertEqual(trainer.current_episode, 3)
            self.assertTrue(os.path.exists(ckpt))
            info = inspect_checkpoint(ckpt)
            self.assertIn("epsilon", info["trainer_state"])

            resumed = factory.create_QLearningTrainer(batch_size=4, memory_size=50, resume_from=ckpt, episodes=2, verbose=False)
            self.assertGreaterEqual(resumed.current_episode, 1)

    def test_stats_warnings_and_csv_export(self):
        trainer = AIFactory({"input_size": 3, "output_size": 2, "hidden_sizes": [6]}).create_GeneticTrainer(
            population_size=3,
            generations=6,
            seed=1,
            verbose=False,
        )
        trainer.train_with_result(lambda m: 7.5)  # Triggers constant reward warning
        trainer.stats.observe_state([500.0, 0.0, 0.0])  # Triggers unnormalized input warning
        self.assertTrue(any("Large input magnitude" in w for w in trainer.stats.warnings))
        self.assertTrue(any("constant" in w.lower() for w in trainer.stats.warnings))

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = os.path.join(tmp_dir, "metrics.csv")
            trainer.stats.export_csv(csv_path)
            with open(csv_path, encoding="utf-8") as f:
                lines = f.read().strip().splitlines()
            self.assertEqual(len(lines), 7)  # header + 6 generations

    def test_action_modes_multi_binary_and_continuous(self):
        net = SimpleNN_Pytorch(3, 2, [4], output_activation="tanh")
        adapter = PyTorchAdapter(net)
        mb = adapter.predict_action([0.1, 0.2, 0.3], action_mode="multi_binary")
        self.assertIsInstance(mb, list)
        self.assertEqual(len(mb), 2)
        self.assertTrue(all(v in (0, 1) for v in mb))

        cont = adapter.predict_action([0.1, 0.2, 0.3], action_mode="continuous", action_bounds=(-5.0, 5.0))
        self.assertIsInstance(cont, np.ndarray)
        self.assertEqual(cont.shape, (2,))
        self.assertTrue(np.all(cont >= -5.0) and np.all(cont <= 5.0))

    @unittest.skipIf(not HAS_GYMNASIUM, "gymnasium is not installed")
    def test_gymnasium_environment_with_both_trainers(self):
        import gymnasium as gym

        raw_env = gym.make("CartPole-v1")
        env = GymnasiumEnvironment(raw_env)
        try:
            self.assertEqual(env.state_size, 4)
            self.assertEqual(env.action_size, 2)

            ga = GeneticTrainer(env.state_size, env.action_size, hidden_sizes=[8], generations=2, population_size=4, num_trials=1, seed=42, verbose=False)
            ga_res = ga.train_with_result(env)
            self.assertEqual(ga_res.iterations_completed, 2)

            dqn = QLearningTrainer(env=env, hidden_sizes=[8], episodes=2, batch_size=4, memory_size=100, seed=42, verbose=False)
            dqn_res = dqn.train_environment_with_result(env, max_steps_per_episode=50)
            self.assertEqual(dqn_res.iterations_completed, 2)
        finally:
            env.close()

    @unittest.skipIf(not HAS_PYGAME, "pygame is not installed")
    def test_pygame_hud_draw_headless(self):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame

        pygame.init()
        surface = pygame.Surface((400, 300))
        trainer = AIFactory({"input_size": 4, "output_size": 2, "hidden_sizes": [6]}).create_GeneticTrainer(
            population_size=4,
            seed=42,
            verbose=False,
        )
        trainer.select_action([0.1, 0.2, 0.3, 0.4])
        trainer.reward(1.0)
        trainer.draw(surface, (10, 10))
        pygame.quit()


if __name__ == "__main__":
    unittest.main()
