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
    GeneticTrainer,
    PyTorchAdapter,
    QLearningTrainer,
    TargetSeekEnvironment,
    TensorFlowAdapter,
    load_model,
    save_model,
)

HAS_TF = importlib.util.find_spec("tensorflow") is not None


def _random_baseline_score(seed: int, episodes: int = 10) -> float:
    env = TargetSeekEnvironment(max_steps=60, seed=seed)
    rng = np.random.default_rng(seed)
    totals = []
    for _ in range(episodes):
        env.reset()
        ep_sum = 0.0
        done = False
        while not done:
            _, r, term, trunc, _ = env.step(int(rng.integers(0, 3)))
            ep_sum += r
            done = term or trunc
        totals.append(ep_sum)
    return float(np.mean(totals))


def _evaluate_greedy(model, seed: int, episodes: int = 10) -> float:
    from pyforgeai import wrap_model

    env = TargetSeekEnvironment(max_steps=60, seed=seed)
    adapter = wrap_model(model)
    totals = []
    for ep in range(episodes):
        obs = env.reset(seed=seed + 500 + ep)
        ep_sum = 0.0
        done = False
        while not done:
            act = int(adapter.predict_action(obs, deterministic=True))
            obs, r, term, trunc, _ = env.step(act)
            ep_sum += r
            done = term or trunc
        totals.append(ep_sum)
    return float(np.mean(totals))


class TestLearningAndParity(unittest.TestCase):
    def test_genetic_learns_target_seek_across_three_seeds(self):
        for seed in (11, 22, 33):
            baseline = _random_baseline_score(seed)
            env = TargetSeekEnvironment(max_steps=60, seed=seed)
            trainer = GeneticTrainer(
                input_size=env.state_size,
                output_size=env.action_size,
                hidden_sizes=[12, 12],
                generations=15,
                population_size=18,
                num_trials=2,
                mutation_rate=0.08,
                mutation_strength=0.25,
                seed=seed,
                verbose=False,
            )
            res = trainer.train_with_result(env)
            trained_score = _evaluate_greedy(res.best_model, seed)
            self.assertGreater(trained_score, baseline + 10.0, f"GA failed to beat random on seed {seed}")

    def test_genetic_seed_reproducibility(self):
        env1 = TargetSeekEnvironment(max_steps=40, seed=99)
        env2 = TargetSeekEnvironment(max_steps=40, seed=99)
        t1 = GeneticTrainer(4, 3, hidden_sizes=[8], generations=4, population_size=6, num_trials=1, seed=99, verbose=False)
        t2 = GeneticTrainer(4, 3, hidden_sizes=[8], generations=4, population_size=6, num_trials=1, seed=99, verbose=False)
        r1 = t1.train_with_result(env1)
        r2 = t2.train_with_result(env2)
        self.assertEqual(r1.history, r2.history)

    def test_dqn_pytorch_learns_target_seek_across_three_seeds(self):
        for seed in (101, 202, 303):
            baseline = _random_baseline_score(seed)
            env = TargetSeekEnvironment(max_steps=60, seed=seed)
            trainer = QLearningTrainer(
                env=env,
                type_model="Pytorch",
                episodes=45,
                lr=3e-3,
                batch_size=32,
                memory_size=2000,
                target_update=50,
                hidden_sizes=[24, 24],
                epsilon_start=1.0,
                epsilon_end=0.05,
                epsilon_decay=0.92,
                loss_type="huber",
                greedy_eval_episodes=3,
                seed=seed,
                verbose=False,
            )
            res = trainer.train_environment_with_result(env)
            trained_score = _evaluate_greedy(res.best_model, seed)
            self.assertGreater(trained_score, baseline + 10.0, f"PyTorch DQN failed to beat random on seed {seed}")

    @unittest.skipIf(not HAS_TF, "TensorFlow is not installed")
    def test_tensorflow_dqn_and_genetic_learn_and_cross_backend_load(self):
        seed = 404
        baseline = _random_baseline_score(seed)
        env = TargetSeekEnvironment(max_steps=60, seed=seed)

        dqn_tf = QLearningTrainer(
            env=env,
            type_model="Tensorflow",
            episodes=40,
            lr=3e-3,
            batch_size=32,
            memory_size=2000,
            target_update=50,
            hidden_sizes=[24, 24],
            epsilon_start=1.0,
            epsilon_end=0.05,
            epsilon_decay=0.92,
            loss_type="huber",
            greedy_eval_episodes=3,
            seed=seed,
            verbose=False,
        )
        res_tf = dqn_tf.train_environment_with_result(env)
        trained_tf_score = _evaluate_greedy(res_tf.best_model, seed)
        self.assertGreater(trained_tf_score, baseline + 10.0)

        # Cross-backend save/load: TensorFlow -> PyTorch produces identical outputs
        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt = os.path.join(tmp_dir, "tf_dqn.pyforge")
            save_model(res_tf.best_model, ckpt, best_score=res_tf.best_score)
            loaded_pt = load_model(ckpt, backend="Pytorch")
            obs = np.array([0.2, 0.8, 0.6, 0.03], dtype=np.float32)
            out_tf = TensorFlowAdapter(res_tf.best_model).predict(obs)
            out_pt = PyTorchAdapter(loaded_pt).predict(obs)
            np.testing.assert_allclose(out_tf, out_pt, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
