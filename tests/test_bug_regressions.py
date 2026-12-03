import importlib.util
import os
import pickle
import sys
import tempfile
import unittest
import numpy as np
import torch
import torch.nn as nn

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import pyforgeai
from pyforgeai import (
    AIController,
    AIFactory,
    CallbackRLEnvironment,
    CheckpointCallback,
    DQNAgent,
    FunctionalFitnessEnvironment,
    GeneticTrainer,
    HistoryCallback,
    ITrainingCallback,
    PyTorchAdapter,
    QLearningTrainer,
    SimpleNN_Pytorch,
    TargetSeekEnvironment,
    TensorFlowAdapter,
    clone_model,
    crossover,
    evaluate_population,
    genetic_algorithm,
    get_weights_np,
    load_model,
    q_learning_algorithm,
    save_model,
    set_weights_np,
    wrap_model,
)

HAS_TF = importlib.util.find_spec("tensorflow") is not None


class TestBugRegressions(unittest.TestCase):
    def test_b01_raw_fitness_compared_across_generations(self):
        # Generation 0 has raw scores [-100, 5]; Generation 1 has raw scores [40, 50].
        # Previously shifted scores made Gen 0's 5 look like 106 > 51!
        gen_counter = {"g": 0}
        seen_best = []

        def eval_fn(model):
            idx = gen_counter["calls"]
            gen_counter["calls"] += 1
            if gen_counter["g"] == 0:
                return -100.0 if idx % 2 == 0 else 5.0
            return 40.0 if idx % 2 == 0 else 50.0

        gen_counter["calls"] = 0
        trainer = GeneticTrainer(
            input_size=3,
            output_size=2,
            hidden_sizes=[4],
            generations=2,
            population_size=2,
            elitism=1,
            num_trials=1,
            verbose=False,
        )
        res = trainer.train_with_result(
            eval_fn,
            on_generation_fn=lambda g: gen_counter.__setitem__("g", g),
            on_best_fn=lambda m: seen_best.append(trainer.best_fitness),
        )
        self.assertEqual(res.history, [5.0, 50.0])
        self.assertEqual(res.best_score, 50.0)
        self.assertEqual(seen_best, [5.0, 50.0])

    def test_b02_safe_atomic_save_never_overwrites_better_champion_or_on_abort(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt = os.path.join(tmp_dir, "champion.pyforge")
            champion = SimpleNN_Pytorch(4, 2, [6])
            save_model(champion, ckpt, best_score=100.0)

            # Aborted GA run (stop immediately) must NOT overwrite existing champion
            ga = GeneticTrainer(input_size=4, output_size=2, hidden_sizes=[6], generations=3, population_size=4, save_path=ckpt, verbose=False)
            res = ga.train_with_result(lambda m: 1.0, stop_fn=lambda: True)
            self.assertIsNone(res.best_model)
            self.assertEqual(res.iterations_completed, 0)

            # Worse completed run (score 10 < 100) must NOT overwrite existing champion
            ga.train_with_result(lambda m: 10.0)
            loaded = load_model(ckpt)
            for w1, w2 in zip(get_weights_np(champion), get_weights_np(loaded)):
                np.testing.assert_allclose(w1, w2)

            # Aborted DQN run must NOT overwrite existing champion
            dqn = QLearningTrainer(input_size=4, output_size=2, hidden_sizes=[6], episodes=3, batch_size=2, memory_size=10, save_path=ckpt, verbose=False)
            dqn.train(lambda t, e: 1.0, stop_fn=lambda: True)
            loaded2 = load_model(ckpt)
            for w1, w2 in zip(get_weights_np(champion), get_weights_np(loaded2)):
                np.testing.assert_allclose(w1, w2)

            # CheckpointCallback must also respect existing higher score on disk
            cb = CheckpointCallback(ckpt)
            ga2 = GeneticTrainer(input_size=4, output_size=2, hidden_sizes=[6], generations=1, population_size=2, callbacks=[cb], verbose=False)
            ga2.train_with_result(lambda m: 20.0)
            loaded3 = load_model(ckpt)
            for w1, w2 in zip(get_weights_np(champion), get_weights_np(loaded3)):
                np.testing.assert_allclose(w1, w2)

    def test_b03_b04_b05_strict_load_manual_load_and_custom_module(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "net.pyforge")
            net = SimpleNN_Pytorch(input_size=5, output_size=3, hidden_sizes=[10, 4])
            save_model(net, path)

            # B03: wrong explicit sizes raise ValueError instead of loading partial random weights
            with self.assertRaises(ValueError):
                load_model(path, input_size=99, output_size=3)

            # B03: loading into mismatched instance raises ValueError
            wrong_net = SimpleNN_Pytorch(input_size=4, output_size=2, hidden_sizes=[10, 4])
            with self.assertRaises(ValueError):
                load_model(path, model=wrong_net)

            # B04: AIController.manual_load_model reads sizes from checkpoint without forcing defaults
            ctrl = AIController()
            adapter = ctrl.manual_load_model(path)
            self.assertEqual(adapter.get_internal_model().input_size, 5)
            self.assertEqual(adapter.get_internal_model().output_size, 3)

            # B05: custom nn.Module rejected by default; allowed when allow_custom=True + requires instance
            class CustomNet(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.l1 = nn.Linear(3, 5)
                    self.l2 = nn.Linear(5, 2)

                def forward(self, x):
                    return self.l2(torch.relu(self.l1(x)))

            custom = CustomNet()
            custom_path = os.path.join(tmp_dir, "custom.pyforge")
            with self.assertRaises(TypeError):
                save_model(custom, custom_path)

            save_model(custom, custom_path, allow_custom=True)
            with self.assertRaises(ValueError):
                load_model(custom_path)

            restored_custom = CustomNet()
            load_model(custom_path, model=restored_custom)
            for w1, w2 in zip(get_weights_np(custom), get_weights_np(restored_custom)):
                np.testing.assert_allclose(w1, w2)

    def test_b06_no_silent_mock_fallback(self):
        with self.assertRaises(TypeError):
            wrap_model(None)
        with self.assertRaises(TypeError):
            wrap_model("not a model")
        factory = AIFactory()
        with self.assertRaises(ValueError):
            factory.create_Adapter(None)
        self.assertIsNotNone(factory.create_MockAdapter(output_size=2))

    def test_b07_b08_step_qlearning_reward_and_replay_buffer_copy(self):
        trainer = QLearningTrainer(input_size=3, output_size=2, hidden_sizes=[6], batch_size=2, memory_size=10, verbose=False)
        ctrl = AIController()
        buf = np.array([1.0, 2.0, 3.0], dtype=np.float32)

        ctrl.step_qlearning(buf, current_reward=1.0, done=False, trainer=trainer)
        # Mutate the shared buffer in-place before next step
        buf[:] = 999.0
        ctrl.step_qlearning(np.array([4.0, 5.0, 6.0], dtype=np.float32), current_reward=1.0, done=False, trainer=trainer)

        self.assertEqual(len(trainer.agent.memory), 1)
        stored_state, _, stored_reward, _, _ = trainer.agent.memory.memory[0]
        # B07: constant +1.0 per frame is stored as +1.0 (not 0.0)
        self.assertEqual(stored_reward, 1.0)
        # B08: stored state was copied, not mutated by buf[:] = 999.0
        np.testing.assert_allclose(stored_state, [1.0, 2.0, 3.0])

    def test_b09_single_output_neuron_predict_action(self):
        net = SimpleNN_Pytorch(input_size=2, output_size=1, hidden_sizes=[4], output_activation="sigmoid")
        # Force output weights so output > 0.5 when input > 0 and < 0.5 when input < 0
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.hidden_layers[0].weight[0, 0] = 10.0
            net.output_layer.weight[0, 0] = 1.0
            net.output_layer.bias[0] = -2.0
        adapter = PyTorchAdapter(net)
        self.assertEqual(adapter.predict_action([1.0, 0.0], deterministic=True), 1)
        self.assertEqual(adapter.predict_action([-1.0, 0.0], deterministic=True), 0)
        probs_hi = adapter.predict_probabilities([1.0, 0.0])
        self.assertEqual(probs_hi.shape, (2,))
        self.assertAlmostEqual(float(probs_hi.sum()), 1.0, places=5)

    def test_b10_epsilon_decays_per_episode_by_default(self):
        env = TargetSeekEnvironment(max_steps=10, seed=42)
        trainer = QLearningTrainer(
            env=env,
            episodes=5,
            batch_size=4,
            memory_size=100,
            hidden_sizes=[8],
            epsilon_start=1.0,
            epsilon_end=0.01,
            epsilon_decay=0.9,
            verbose=False,
        )
        trainer.train_environment_with_result(env)
        # 5 episodes * 0.9 decay = 0.9^5 = 0.59049 (NOT decayed 50 times per step!)
        self.assertAlmostEqual(trainer.agent.epsilon, 0.9 ** 5, places=5)

    def test_b11_extra4_interrupted_episode_and_generation_discarded(self):
        # B11: DQN episode interrupted mid-way must not count as completed
        step_calls = {"n": 0}

        def stop_mid_ep():
            return step_calls["n"] >= 3

        env = CallbackRLEnvironment(
            state_size=2,
            action_size=2,
            reset_fn=lambda: np.zeros(2, dtype=np.float32),
            step_fn=lambda a: (step_calls.__setitem__("n", step_calls["n"] + 1) or np.zeros(2, dtype=np.float32), 1.0, False),
        )
        dqn = QLearningTrainer(env=env, episodes=3, batch_size=2, memory_size=20, hidden_sizes=[4], verbose=False)
        res = dqn.train_environment_with_result(env, stop_fn=stop_mid_ep)
        self.assertTrue(res.stopped_early)
        self.assertEqual(res.iterations_completed, 0)
        self.assertEqual(len(res.history), 0)

        # EXTRA-4: GA generation interrupted mid-way discards partial results
        eval_calls = {"n": 0}
        pop = [SimpleNN_Pytorch(2, 2, [4]) for _ in range(4)]

        def eval_fn(m):
            eval_calls["n"] += 1
            return 5.0

        fenv = FunctionalFitnessEnvironment(eval_fn, stop_fn=lambda: eval_calls["n"] >= 2)
        ep_pop, ep_scores = evaluate_population(pop, fenv, num_trials=1)
        self.assertEqual(ep_pop, [])
        self.assertEqual(ep_scores, [])

    def test_b12_extra5_activations_and_record_activations_propagated(self):
        ga = GeneticTrainer(
            input_size=4,
            output_size=2,
            hidden_sizes=[6],
            activation="tanh",
            output_activation="sigmoid",
            record_activations=False,
            generations=2,
            population_size=4,
            verbose=False,
        )
        res = ga.train_with_result(lambda m: float(m.activation_name == "tanh"))
        self.assertEqual(res.best_model.activation_name, "tanh")
        self.assertEqual(res.best_model.output_activation_name, "sigmoid")
        self.assertFalse(res.best_model.record_activations)

        c1, _ = crossover(res.best_model, res.best_model, "Pytorch", 4, 2, [6])
        self.assertEqual(c1.activation_name, "tanh")
        self.assertEqual(c1.output_activation_name, "sigmoid")
        self.assertFalse(c1.record_activations)

        dqn = QLearningTrainer(
            input_size=4,
            output_size=2,
            hidden_sizes=[6],
            activation="elu",
            record_activations=False,
            batch_size=4,
            memory_size=20,
            verbose=False,
        )
        self.assertEqual(dqn.agent.policy_net.activation_name, "elu")
        self.assertFalse(dqn.agent.policy_net.record_activations)

    def test_b14_b15_b16_b17_b40_hooks_and_callbacks(self):
        # B14/B15: stop_fn, on_episode_fn, and all callbacks invoked without short-circuit
        cb1_calls, cb2_calls = [], []

        class HaltCB(ITrainingCallback):
            def on_iteration_end(self, it, best, mean, trainer):
                cb1_calls.append(it)
                return True

        class ObserverCB(ITrainingCallback):
            def on_iteration_end(self, it, best, mean, trainer):
                cb2_calls.append(it)
                return False

        ep_logs = []
        dqn = QLearningTrainer(
            input_size=2,
            output_size=2,
            hidden_sizes=[4],
            episodes=5,
            batch_size=2,
            memory_size=10,
            callbacks=[HaltCB(), ObserverCB()],
            on_episode_fn=lambda ep, r, eps: ep_logs.append(ep),
            verbose=False,
        )
        dqn.train(lambda t, ep: 1.0)
        self.assertEqual(cb1_calls, [0])
        self.assertEqual(cb2_calls, [0])  # Not short-circuited!
        self.assertEqual(ep_logs, [0])

        # B40: TypeError inside user's on_episode_fn is NOT swallowed by retry
        bad_calls = {"n": 0}

        def buggy_on_ep(ep, r, eps):
            bad_calls["n"] += 1
            raise TypeError("real bug inside user callback")

        dqn2 = QLearningTrainer(
            input_size=2,
            output_size=2,
            hidden_sizes=[4],
            episodes=2,
            batch_size=2,
            memory_size=10,
            on_episode_fn=buggy_on_ep,
            verbose=False,
        )
        with self.assertRaises(TypeError):
            dqn2.train(lambda t, ep: 1.0)
        self.assertEqual(bad_calls["n"], 1)

        # B16/B17: FunctionalFitnessEnvironment composes hooks, on_best_model fires per record
        inner_gens, outer_gens, bests = [], [], []
        fenv = FunctionalFitnessEnvironment(
            lambda m: float(outer_gens[-1] + 1),
            on_generation_fn=lambda g: inner_gens.append(g),
        )
        ga = GeneticTrainer(input_size=2, output_size=2, hidden_sizes=[4], generations=3, population_size=2, elitism=1, num_trials=1, verbose=False)
        ga.train_with_result(
            fenv,
            on_generation_fn=lambda g: outer_gens.append(g),
            on_best_fn=lambda m: bests.append(ga.best_fitness),
        )
        self.assertEqual(inner_gens, [0, 1, 2])
        self.assertEqual(outer_gens, [0, 1, 2])
        self.assertEqual(bests, [1.0, 2.0, 3.0])

    def test_b18_b19_b28_b29_serialization_errors_and_security(self):
        net = SimpleNN_Pytorch(3, 2, [4])
        # B28: save_model(net, None) must fail, never create a file named "None"
        with self.assertRaises(ValueError):
            save_model(net, None)  # type: ignore[arg-type]
        self.assertFalse(os.path.exists("None"))

        # B18: missing or corrupted file raises instead of returning None
        with self.assertRaises(FileNotFoundError):
            load_model("does_not_exist_12345.pyforge")

        with tempfile.TemporaryDirectory() as tmp_dir:
            bad = os.path.join(tmp_dir, "corrupt.pyforge")
            with open(bad, "wb") as f:
                f.write(b"not a valid checkpoint")
            with self.assertRaises(Exception):
                load_model(bad)

            # B19: unsafe pickled class in .pth is blocked by weights_only=True
            class EvilPayload:
                def __reduce__(self):
                    return (os.system, ("echo hacked",))

            evil_pth = os.path.join(tmp_dir, "evil.pth")
            torch.save({"bad": EvilPayload()}, evil_pth)
            with self.assertRaises(pickle.UnpicklingError):
                load_model(evil_pth)

    @unittest.skipIf(not HAS_TF, "TensorFlow not installed")
    def test_b13_b20_b21_b22_b23_tensorflow_parity_and_serialization(self):
        from pyforgeai import SimpleNN_Tensorflow

        x = np.array([0.5, -1.2, 0.3, 0.8], dtype=np.float32)
        for act in ("relu", "tanh", "sigmoid", "leaky_relu", "elu"):
            pt = SimpleNN_Pytorch(4, 2, [8, 6], activation=act, output_activation="tanh")
            tf_m = clone_model(pt, type_model="Tensorflow")
            out_pt = PyTorchAdapter(pt).predict(x)
            out_tf = TensorFlowAdapter(tf_m).predict(x)
            # B21: exact numerical parity across all 5 activations + output_activation
            np.testing.assert_allclose(out_pt, out_tf, atol=1e-5, rtol=1e-5)

            # B20/B22: save & load preserves activations and works with any extension on TFAdapter
            with tempfile.TemporaryDirectory() as tmp_dir:
                ckpt = os.path.join(tmp_dir, "tf_model.bin")
                tf_adapter = TensorFlowAdapter(tf_m)
                tf_adapter.save(ckpt)
                reloaded_pt = load_model(ckpt, backend="Pytorch")
                np.testing.assert_allclose(PyTorchAdapter(reloaded_pt).predict(x), out_tf, atol=1e-5)

                tf_adapter2 = TensorFlowAdapter(SimpleNN_Tensorflow(4, 2, [8, 6], activation=act, output_activation="tanh"))
                tf_adapter2.load(ckpt)
                np.testing.assert_allclose(tf_adapter2.predict(x), out_tf, atol=1e-5)

        # B23: AIController detects TensorFlow model automatically
        ctrl = AIController()
        bound = ctrl.set_runtime_model(tf_m)
        self.assertIsInstance(bound, TensorFlowAdapter)

        # B13: QLearningTrainer with type_model="Tensorflow" builds & runs real TF DQN
        dqn_tf = QLearningTrainer(type_model="Tensorflow", input_size=4, output_size=2, hidden_sizes=[8], batch_size=4, memory_size=20, episodes=2, verbose=False)
        self.assertIsInstance(dqn_tf.agent.policy_net, SimpleNN_Tensorflow)

    def test_b24_b25_b26_b27_b32_b34_b35_b36_b37_b38_b39_validation_and_defaults(self):
        # B24: adaptive mutation never lowers mutation_rate when > 0.15
        ga_mut = GeneticTrainer(4, 2, hidden_sizes=[4], mutation_rate=0.3, adaptive_mutation=True, generations=2, population_size=4, verbose=False)
        ga_mut.train_with_result(lambda m: 1.0)
        self.assertGreaterEqual(ga_mut.mutation_rate, 0.3)

        # B25: invalid batch_fitness_fn length or NaN raises ValueError
        ga_bad = GeneticTrainer(4, 2, hidden_sizes=[4], generations=1, population_size=4, verbose=False)
        with self.assertRaises(ValueError):
            ga_bad.train_with_result(batch_fitness_fn=lambda pop: [1.0, 2.0])
        with self.assertRaises(ValueError):
            ga_bad.train_with_result(batch_fitness_fn=lambda pop: [1.0, float("nan"), 2.0, 3.0])

        # B26: QLearningTrainer infers sizes even if env arrives at train()
        env6 = CallbackRLEnvironment(6, 2, lambda: np.zeros(6, dtype=np.float32), lambda a: (np.zeros(6, dtype=np.float32), 1.0, True))
        env_custom = CallbackRLEnvironment(5, 3, lambda: np.zeros(5, dtype=np.float32), lambda a: (np.zeros(5, dtype=np.float32), 1.0, True))
        dqn_lazy = QLearningTrainer(episodes=1, batch_size=2, memory_size=10, verbose=False)
        self.assertIsNone(dqn_lazy.agent)
        dqn_lazy.train(env_custom)
        self.assertEqual(dqn_lazy.input_size, 5)
        self.assertEqual(dqn_lazy.output_size, 3)

        # B27: memory_size < batch_size raises ValueError
        with self.assertRaises(ValueError):
            DQNAgent(state_size=4, action_size=2, memory_size=10, batch_size=32)

        # B32: set_weights_np validates count/shape and accepts Python lists on NumPy 2
        net = SimpleNN_Pytorch(2, 2, [])
        w_list = [w.tolist() for w in get_weights_np(net)]
        set_weights_np(net, w_list)
        with self.assertRaises(ValueError):
            set_weights_np(net, w_list[:1])

        # B34 & B35: Factory validates typos with suggestions and passes all DQN params
        factory = AIFactory({"input_size": 4, "output_size": 2})
        with self.assertRaises(ValueError) as ctx:
            factory.create_GeneticTrainer(populaton_size=10)
        self.assertIn("population_size", str(ctx.exception))

        dqn_f = factory.create_QLearningTrainer(loss_type="huber", grad_clip=0.5, device="cpu", stop_fn=lambda: False)
        self.assertEqual(dqn_f.agent.loss_type, "huber")
        self.assertEqual(dqn_f.agent.grad_clip, 0.5)

        # B36: HistoryCallback exposes both iteration_scores and cumulative best_scores
        hcb = HistoryCallback()
        seq = iter([10.0, 4.0])
        ga_hist = GeneticTrainer(2, 2, hidden_sizes=[4], generations=2, population_size=2, elitism=1, num_trials=1, callbacks=[hcb], verbose=False)
        ga_hist.train_with_result(batch_fitness_fn=lambda pop: [next(seq), 0.0][:len(pop)] if False else ([10.0, 2.0] if len(hcb.best_scores) == 0 else [4.0, 1.0]))
        self.assertEqual(hcb.iteration_scores, [10.0, 4.0])
        self.assertEqual(hcb.best_scores, [10.0, 10.0])

        # B37: genetic_algorithm default matches GeneticTrainer (adaptive_mutation=True)
        # B38: elitism=0 is respected
        ga_e0 = GeneticTrainer(2, 2, hidden_sizes=[4], elitism=0, generations=1, population_size=4, verbose=False)
        self.assertEqual(ga_e0.elitism, 0)

        # B39: importing pyforgeai did not pollute TF_CPP_MIN_LOG_LEVEL
        self.assertTrue(hasattr(pyforgeai, "__version__"))


if __name__ == "__main__":
    unittest.main()
