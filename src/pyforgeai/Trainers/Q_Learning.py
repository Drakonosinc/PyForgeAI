from __future__ import annotations

from collections import deque
import inspect
import math
import os
import random
from typing import Any, Callable, Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ..Adapters import wrap_model
from ..Adapters.PyTorch_Adapter import resolve_torch_device
from ..Environments.Game_Bridge_Env import unpack_step_result
from ..Interfaces.IEnvironment import IEnvironment
from ..Interfaces.ITrainer import ITrainer, ITrainingCallback, TrainingResult
from ..Models.Model_Builder import (
    build_model,
    clone_model,
    get_weights_np,
    load_tensorflow,
    normalize_backend_name,
    set_weights_np,
)
from ..Serialization.Model_Serializer import inspect_checkpoint, load_model, save_model
from .Training_Stats import TrainingStats

_VALID_LOSS_TYPES = ("mse", "huber")
_VALID_DECAY_MODES = ("episode", "step")


class ReplayMemory:
    """Fixed-capacity experience replay buffer storing copied `(state, action, reward, next_state, terminated)` transitions."""

    def __init__(self, capacity: int = 10000, rng: random.Random | None = None) -> None:
        if int(capacity) <= 0:
            raise ValueError("ReplayMemory capacity must be a positive integer.")
        self.memory: deque[tuple[Any, ...]] = deque(maxlen=int(capacity))
        self._rng = rng or random

    def push(self, transition: tuple[Any, ...]) -> None:
        state, action, reward, next_state, terminated = transition
        s_copy = np.array(state, dtype=np.float32, copy=True) if isinstance(state, (np.ndarray, list, tuple)) else state
        ns_copy = (
            np.array(next_state, dtype=np.float32, copy=True)
            if isinstance(next_state, (np.ndarray, list, tuple))
            else next_state
        )
        self.memory.append((s_copy, int(action), float(reward), ns_copy, bool(terminated)))

    def sample(self, batch_size: int) -> list[tuple[Any, ...]]:
        return self._rng.sample(self.memory, int(batch_size))

    def __len__(self) -> int:
        return len(self.memory)


class DQNAgent:
    """Deep Q-Network agent with full PyTorch and TensorFlow (`tf.GradientTape`) parity."""

    def __init__(
        self,
        type_model: str = "Pytorch",
        state_size: int = 6,
        action_size: int = 2,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        memory_size: int = 10000,
        batch_size: int = 32,
        target_update: int = 100,
        hidden_sizes: Sequence[int] | None = None,
        activation: str = "relu",
        output_activation: str | None = None,
        record_activations: bool = True,
        double_dqn: bool = True,
        loss_type: str = "mse",
        grad_clip: float | None = 1.0,
        device: str | torch.device | None = None,
        epsilon_decay_mode: str = "episode",
        seed: int | None = None,
    ) -> None:
        if int(state_size) <= 0 or int(action_size) <= 0:
            raise ValueError("state_size and action_size must be positive integers.")
        if int(batch_size) <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if int(memory_size) < int(batch_size):
            raise ValueError(
                f"memory_size ({int(memory_size)}) must be >= batch_size ({int(batch_size)}); "
                "otherwise optimization would never run."
            )
        if float(lr) <= 0.0:
            raise ValueError("lr must be strictly positive.")
        if not (0.0 <= float(gamma) <= 1.0):
            raise ValueError("gamma must be in [0.0, 1.0].")
        if not (0.0 <= float(epsilon_end) <= float(epsilon_start) <= 1.0):
            raise ValueError("Require 0.0 <= epsilon_end <= epsilon_start <= 1.0.")
        if not (0.0 < float(epsilon_decay) <= 1.0):
            raise ValueError("epsilon_decay must be in (0.0, 1.0].")
        if int(target_update) < 1:
            raise ValueError("target_update must be at least 1.")

        loss_norm = str(loss_type).strip().lower()
        if loss_norm not in _VALID_LOSS_TYPES:
            raise ValueError(f"Unknown loss_type '{loss_type}'. Choose from {list(_VALID_LOSS_TYPES)}.")

        decay_mode = str(epsilon_decay_mode).strip().lower()
        if decay_mode not in _VALID_DECAY_MODES:
            raise ValueError(f"Unknown epsilon_decay_mode '{epsilon_decay_mode}'. Choose from {list(_VALID_DECAY_MODES)}.")

        self.type_model = normalize_backend_name(type_model)
        self.state_size = int(state_size)
        self.action_size = int(action_size)
        self._hidden_sizes = [128] if hidden_sizes is None else [int(h) for h in hidden_sizes]
        self.activation = str(activation).lower()
        self.output_activation = output_activation.lower() if output_activation else None
        self.record_activations = bool(record_activations)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon_start)
        self.epsilon_min = float(epsilon_end)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon_decay_mode = decay_mode
        self.batch_size = int(batch_size)
        self.steps_done = 0
        self.target_update = int(target_update)
        self.double_dqn = bool(double_dqn)
        self.loss_type = loss_norm
        self.grad_clip = float(grad_clip) if grad_clip is not None else None
        self.seed = seed
        self._rng = random.Random(seed)

        self.memory = ReplayMemory(memory_size, rng=self._rng)

        self.policy_net = build_model(
            self.type_model,
            self.state_size,
            self.action_size,
            hidden_sizes=self._hidden_sizes,
            activation=self.activation,
            record_activations=self.record_activations,
            output_activation=self.output_activation,
            seed=seed,
        )
        self.target_net = build_model(
            self.type_model,
            self.state_size,
            self.action_size,
            hidden_sizes=self._hidden_sizes,
            activation=self.activation,
            record_activations=False,
            output_activation=self.output_activation,
            seed=seed,
        )
        set_weights_np(self.target_net, get_weights_np(self.policy_net))

        if self.type_model == "Pytorch":
            self.device = resolve_torch_device(self.policy_net, device=device)
            self.policy_net.to(self.device)
            self.target_net.to(self.device)
            self.target_net.eval()
            self.optimizer: Any = optim.Adam(self.policy_net.parameters(), lr=float(lr))
            self.loss_fn: Any = nn.SmoothL1Loss() if self.loss_type == "huber" else nn.MSELoss()
            self._tf = None
        else:
            tf = load_tensorflow(optional=False)
            self._tf = tf
            self.device = "cpu"
            self.optimizer = tf.keras.optimizers.Adam(learning_rate=float(lr))
            self.loss_fn = tf.keras.losses.Huber() if self.loss_type == "huber" else None
            self._tf_train_step_fn = self._build_tf_train_step(tf)

    def decay_epsilon(self) -> float:
        """Apply one decay step to epsilon, clamped at `epsilon_min`."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def select_action(self, state: np.ndarray | list[float], deterministic: bool = False) -> int:
        if not deterministic and self._rng.random() < self.epsilon:
            return self._rng.randrange(self.action_size)

        if self.type_model == "Pytorch":
            with torch.no_grad():
                tensor_state = torch.as_tensor(
                    np.asarray(state, dtype=np.float32),
                    dtype=torch.float32,
                    device=self.device,
                )
                q_values = self.policy_net(tensor_state)
                return int(torch.argmax(q_values).item())

        tf = self._tf
        x = tf.convert_to_tensor(np.asarray(state, dtype=np.float32), dtype=tf.float32)
        if len(x.shape) == 1:
            x = tf.expand_dims(x, axis=0)
        q_values = self.policy_net(x, training=False)
        return int(tf.argmax(q_values[0]).numpy())

    def store_transition(
        self,
        state: np.ndarray | list[float],
        action: int,
        reward: float,
        next_state: np.ndarray | list[float],
        terminated: bool,
    ) -> None:
        s_copy = np.array(state, dtype=np.float32, copy=True)
        ns_copy = np.array(next_state, dtype=np.float32, copy=True)
        self.memory.push((s_copy, int(action), float(reward), ns_copy, bool(terminated)))

    def optimize_model(self) -> float | None:
        if len(self.memory) < self.batch_size:
            return None

        transitions = self.memory.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zip(*transitions)
        states_np = np.asarray(states, dtype=np.float32)
        next_states_np = np.asarray(next_states, dtype=np.float32)
        actions_np = np.asarray(actions, dtype=np.int64)
        rewards_np = np.asarray(rewards, dtype=np.float32)
        dones_np = np.asarray(dones, dtype=np.float32)

        if self.type_model == "Pytorch":
            loss_val = self._optimize_torch(states_np, actions_np, rewards_np, next_states_np, dones_np)
        else:
            loss_val = self._optimize_tf(states_np, actions_np, rewards_np, next_states_np, dones_np)

        if self.epsilon_decay_mode == "step":
            self.decay_epsilon()

        self.steps_done += 1
        if self.steps_done % self.target_update == 0:
            set_weights_np(self.target_net, get_weights_np(self.policy_net))

        return loss_val

    def _optimize_torch(
        self,
        states_np: np.ndarray,
        actions_np: np.ndarray,
        rewards_np: np.ndarray,
        next_states_np: np.ndarray,
        dones_np: np.ndarray,
    ) -> float:
        states_t = torch.as_tensor(states_np, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions_np, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards_np, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states_t = torch.as_tensor(next_states_np, dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(dones_np, dtype=torch.float32, device=self.device).unsqueeze(1)

        current_q = self.policy_net(states_t).gather(1, actions_t)
        with torch.no_grad():
            if self.double_dqn:
                best_next_actions = self.policy_net(next_states_t).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_states_t).gather(1, best_next_actions)
            else:
                next_q = self.target_net(next_states_t).max(1)[0].unsqueeze(1)
            expected_q = rewards_t + (1.0 - dones_t) * self.gamma * next_q

        loss = self.loss_fn(current_q, expected_q)
        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip is not None:
            nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=float(self.grad_clip))
        self.optimizer.step()
        return float(loss.item())

    def _build_tf_train_step(self, tf: Any):
        policy_net = self.policy_net
        target_net = self.target_net
        optimizer = self.optimizer
        double_dqn = self.double_dqn
        gamma = self.gamma
        loss_type = self.loss_type
        loss_fn = self.loss_fn
        grad_clip = self.grad_clip

        @tf.function(reduce_retracing=True)
        def _step(states_t, actions_t, rewards_t, next_states_t, dones_t):
            next_target_q = target_net(next_states_t, training=False)
            if double_dqn:
                best_next = tf.argmax(policy_net(next_states_t, training=False), axis=1, output_type=tf.int32)
                next_q = tf.gather(next_target_q, best_next, batch_dims=1)
            else:
                next_q = tf.reduce_max(next_target_q, axis=1)
            expected_q = tf.stop_gradient(rewards_t + (1.0 - dones_t) * gamma * next_q)

            with tf.GradientTape() as tape:
                q_all = policy_net(states_t, training=True)
                current_q = tf.gather(q_all, actions_t, batch_dims=1)
                if loss_type == "huber":
                    loss = loss_fn(tf.expand_dims(expected_q, axis=1), tf.expand_dims(current_q, axis=1))
                else:
                    loss = tf.reduce_mean(tf.square(current_q - expected_q))

            grads = tape.gradient(loss, policy_net.trainable_variables)
            if grad_clip is not None:
                grads, _ = tf.clip_by_global_norm(grads, float(grad_clip))
            optimizer.apply_gradients(zip(grads, policy_net.trainable_variables))
            return loss

        return _step

    def _optimize_tf(
        self,
        states_np: np.ndarray,
        actions_np: np.ndarray,
        rewards_np: np.ndarray,
        next_states_np: np.ndarray,
        dones_np: np.ndarray,
    ) -> float:
        tf = self._tf
        loss = self._tf_train_step_fn(
            tf.convert_to_tensor(states_np, dtype=tf.float32),
            tf.convert_to_tensor(actions_np, dtype=tf.int32),
            tf.convert_to_tensor(rewards_np, dtype=tf.float32),
            tf.convert_to_tensor(next_states_np, dtype=tf.float32),
            tf.convert_to_tensor(dones_np, dtype=tf.float32),
        )
        return float(loss.numpy())


class QLearningTrainer(ITrainer):
    """Deep Q-Learning trainer supporting `IEnvironment`, episode callables, and frame-by-frame game loops."""

    def __init__(
        self,
        env: IEnvironment | Callable[[QLearningTrainer, int], float] | None = None,
        type_model: str = "Pytorch",
        input_size: int | None = None,
        output_size: int | None = None,
        episodes: int = 500,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        memory_size: int = 10000,
        batch_size: int = 32,
        target_update: int = 100,
        hidden_sizes: Sequence[int] | None = None,
        activation: str = "relu",
        output_activation: str | None = None,
        record_activations: bool = True,
        double_dqn: bool = True,
        loss_type: str = "mse",
        grad_clip: float | None = 1.0,
        device: str | torch.device | None = None,
        epsilon_decay_mode: str = "episode",
        seed: int | None = None,
        resume_from: str | os.PathLike[str] | None = None,
        greedy_eval_episodes: int = 0,
        save_path: str | None = None,
        callbacks: Sequence[ITrainingCallback] | None = None,
        verbose: bool = True,
        stop_fn: Callable[[], bool] | None = None,
        on_episode_fn: Callable[..., Any] | None = None,
    ) -> None:
        if int(episodes) < 1:
            raise ValueError("episodes must be at least 1.")
        if int(greedy_eval_episodes) < 0:
            raise ValueError("greedy_eval_episodes must be non-negative.")

        self.env = env
        self.type_model = normalize_backend_name(type_model)
        self.episodes = int(episodes)
        self.hidden_sizes = [128] if hidden_sizes is None else [int(h) for h in hidden_sizes]
        self.activation = str(activation).lower()
        self.output_activation = output_activation.lower() if output_activation else None
        self.record_activations = bool(record_activations)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay = float(epsilon_decay)
        self.memory_size = int(memory_size)
        self.batch_size = int(batch_size)
        self.target_update = int(target_update)
        self.double_dqn = bool(double_dqn)
        self.loss_type = str(loss_type).lower()
        self.grad_clip = grad_clip
        self.device = device
        self.epsilon_decay_mode = str(epsilon_decay_mode).lower()
        self.seed = seed
        self.resume_from = str(resume_from) if resume_from is not None else None
        self.greedy_eval_episodes = int(greedy_eval_episodes)
        self.save_path = str(save_path) if save_path is not None else None
        self.callbacks = list(callbacks) if callbacks else []
        self.verbose = bool(verbose)
        self.stop_fn = stop_fn
        self.on_episode_fn = on_episode_fn

        self.current_episode = 0
        self.best_reward = float("-inf")
        self.best_model: Any = None
        self.rewards_history: list[float] = []
        self.last_result: TrainingResult | None = None
        self.stats = TrainingStats(
            trainer_type=f"QLearningTrainer({self.type_model})",
            population_size=1,
            epsilon=self.epsilon_start,
        )

        # Frame-by-frame loop state
        self._loop_prev_state: np.ndarray | None = None
        self._loop_prev_action: int | None = None
        self._loop_pending_reward: float = 0.0
        self._loop_episode_reward: float = 0.0
        self._loop_started: bool = False

        inferred_in, inferred_out = self._resolve_sizes(env, input_size, output_size)
        self.input_size: int | None = inferred_in
        self.output_size: int | None = inferred_out
        self.agent: DQNAgent | None = None

        if self.input_size is not None and self.output_size is not None:
            self._init_agent(self.input_size, self.output_size)

    def _resolve_sizes(
        self,
        env: Any,
        input_size: int | None,
        output_size: int | None,
    ) -> tuple[int | None, int | None]:
        resolved_in = int(input_size) if input_size is not None else None
        resolved_out = int(output_size) if output_size is not None else None

        if isinstance(env, IEnvironment):
            env_in = int(env.state_size)
            env_out = int(env.action_size)
            if resolved_in is not None and resolved_in != env_in:
                raise ValueError(
                    f"Configured input_size={resolved_in} does not match environment state_size={env_in}."
                )
            if resolved_out is not None and resolved_out != env_out:
                raise ValueError(
                    f"Configured output_size={resolved_out} does not match environment action_size={env_out}."
                )
            resolved_in = env_in
            resolved_out = env_out
        elif self.resume_from and (resolved_in is None or resolved_out is None):
            info = inspect_checkpoint(self.resume_from)
            arch = info.get("architecture")
            if arch:
                if resolved_in is None:
                    resolved_in = int(arch["input_size"])
                if resolved_out is None:
                    resolved_out = int(arch["output_size"])

        return resolved_in, resolved_out

    def _init_agent(self, input_size: int, output_size: int) -> DQNAgent:
        agent = DQNAgent(
            type_model=self.type_model,
            state_size=input_size,
            action_size=output_size,
            lr=self.lr,
            gamma=self.gamma,
            epsilon_start=self.epsilon_start,
            epsilon_end=self.epsilon_end,
            epsilon_decay=self.epsilon_decay,
            memory_size=self.memory_size,
            batch_size=self.batch_size,
            target_update=self.target_update,
            hidden_sizes=self.hidden_sizes,
            activation=self.activation,
            output_activation=self.output_activation,
            record_activations=self.record_activations,
            double_dqn=self.double_dqn,
            loss_type=self.loss_type,
            grad_clip=self.grad_clip,
            device=self.device,
            epsilon_decay_mode=self.epsilon_decay_mode,
            seed=self.seed,
        )
        if self.resume_from:
            info = inspect_checkpoint(self.resume_from)
            loaded = load_model(
                self.resume_from,
                backend=self.type_model,
                input_size=input_size,
                output_size=output_size,
                hidden_sizes=self.hidden_sizes,
                record_activations=self.record_activations,
            )
            weights = get_weights_np(loaded)
            set_weights_np(agent.policy_net, weights)
            set_weights_np(agent.target_net, weights)
            self.best_model = clone_model(agent.policy_net)
            prev_score = info.get("best_score")
            if prev_score is not None and math.isfinite(float(prev_score)):
                self.best_reward = float(prev_score)
            t_state = info.get("trainer_state") or {}
            if "epsilon" in t_state and t_state["epsilon"] is not None:
                agent.epsilon = float(t_state["epsilon"])
            if "steps_done" in t_state and t_state["steps_done"] is not None:
                agent.steps_done = int(t_state["steps_done"])
            if "current_episode" in t_state and t_state["current_episode"] is not None:
                self.current_episode = int(t_state["current_episode"])
        self.agent = agent
        return agent

    def _require_agent(self, target: Any = None) -> DQNAgent:
        if self.agent is not None:
            if isinstance(target, IEnvironment):
                self._resolve_sizes(target, self.input_size, self.output_size)
            return self.agent
        in_sz, out_sz = self._resolve_sizes(target, self.input_size, self.output_size)
        if in_sz is None or out_sz is None:
            raise ValueError(
                "Could not infer `input_size` and `output_size`. "
                "Either pass `input_size`/`output_size` to QLearningTrainer or provide an `IEnvironment`."
            )
        self.input_size = in_sz
        self.output_size = out_sz
        return self._init_agent(in_sz, out_sz)

    def _invoke_on_episode(self, ep: int, reward: float, epsilon: float) -> None:
        if not callable(self.on_episode_fn):
            return
        sig = inspect.signature(self.on_episode_fn)
        params = list(sig.parameters.values())
        accepts_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        positional_count = sum(
            1
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
        if accepts_varargs or positional_count >= 3:
            self.on_episode_fn(ep, reward, epsilon)
        elif positional_count == 2:
            self.on_episode_fn(ep, reward)
        else:
            self.on_episode_fn(ep)

    def get_action(self, state: np.ndarray | list[float], deterministic: bool = False) -> int:
        agent = self._require_agent()
        return agent.select_action(state, deterministic=deterministic)

    def store_experience(
        self,
        state: np.ndarray | list[float],
        action: int,
        reward: float,
        next_state: np.ndarray | list[float],
        terminated: bool,
    ) -> float | None:
        agent = self._require_agent()
        agent.store_transition(state, action, reward, next_state, terminated)
        return agent.optimize_model()

    def _evaluate_greedy(self, env: IEnvironment, n_episodes: int) -> float:
        agent = self._require_agent(env)
        adapter = wrap_model(agent.policy_net)
        totals: list[float] = []
        for idx in range(n_episodes):
            if self.seed is not None:
                try:
                    s = env.reset(seed=int(self.seed) + 10_000 + idx)
                except TypeError:
                    s = env.reset()
            else:
                s = env.reset()
            ep_total = 0.0
            done = False
            steps = 0
            while not done and steps < 2000:
                a = int(adapter.predict_action(s, deterministic=True))
                s, r, term, trunc, _ = unpack_step_result(env.step(a))
                ep_total += float(r)
                done = term or trunc
                steps += 1
            totals.append(ep_total)
        return float(sum(totals) / len(totals))

    def episode_complete(self, total_reward: float, eval_score: float | None = None) -> bool:
        agent = self._require_agent()
        ep_score = float(total_reward)
        record_candidate = float(eval_score) if eval_score is not None else ep_score
        self.rewards_history.append(ep_score)

        if agent.epsilon_decay_mode == "episode":
            agent.decay_epsilon()

        if record_candidate > self.best_reward:
            self.best_reward = record_candidate
            self.best_model = clone_model(agent.policy_net)
            if self.save_path:
                save_model(
                    self.best_model,
                    self.save_path,
                    best_score=self.best_reward,
                    trainer_state={
                        "epsilon": agent.epsilon,
                        "steps_done": agent.steps_done,
                        "current_episode": self.current_episode + 1,
                    },
                    only_if_better=True,
                )

        mean_recent = float(np.mean(self.rewards_history[-10:]))
        self.stats.record_iteration(
            self.current_episode,
            record_candidate,
            self.best_reward,
            mean_recent,
            epsilon=agent.epsilon,
        )

        if self.verbose and self.current_episode % 10 == 0:
            print(
                f"Episode {self.current_episode}/{self.episodes}: "
                f"Avg Reward = {mean_recent:.2f}, Epsilon = {agent.epsilon:.3f}"
            )

        self.current_episode += 1
        if self.current_episode >= self.episodes:
            if self.verbose:
                print(f"Q-Learning training completed. Best reward: {self.best_reward:.2f}")
            return True
        return False

    def get_best_model(self) -> Any:
        if self.best_model is not None:
            return self.best_model
        return self.agent.policy_net if self.agent is not None else None

    # ------------------------------------------------------------------
    # Frame-by-Frame Game Loop API ("Tu juego manda")
    # ------------------------------------------------------------------

    def select_action(
        self,
        state: np.ndarray | list[float],
        deterministic: bool = False,
    ) -> int:
        """Choose an action for the current frame, automatically learning from the previous frame transition."""
        agent = self._require_agent()
        if not self._loop_started:
            self._loop_started = True
            for cb in self.callbacks:
                cb.on_training_start(self)

        curr_state = np.array(state, dtype=np.float32, copy=True)
        self.stats.individual = 1
        self.stats.observe_state(curr_state)

        if self._loop_prev_state is not None and self._loop_prev_action is not None:
            self.store_experience(
                self._loop_prev_state,
                self._loop_prev_action,
                self._loop_pending_reward,
                curr_state,
                terminated=False,
            )
            self._loop_pending_reward = 0.0

        action = agent.select_action(curr_state, deterministic=deterministic)
        self._loop_prev_state = curr_state
        self._loop_prev_action = action
        return action

    def reward(self, value: float) -> None:
        """Accumulate reward earned on the current frame."""
        val = float(value)
        if not math.isfinite(val):
            raise ValueError(f"Reward must be finite, got {value!r}.")
        self._loop_pending_reward += val
        self._loop_episode_reward += val

    def end_episode(
        self,
        terminated: bool = True,
        truncated: bool = False,
        next_state: np.ndarray | list[float] | None = None,
    ) -> None:
        """Finalize the current episode, flush final transition, decay epsilon, and update stats/checkpoints."""
        self._require_agent()
        if self._loop_prev_state is not None and self._loop_prev_action is not None:
            terminal_obs = (
                np.array(next_state, dtype=np.float32, copy=True)
                if next_state is not None
                else self._loop_prev_state.copy()
            )
            self.store_experience(
                self._loop_prev_state,
                self._loop_prev_action,
                self._loop_pending_reward,
                terminal_obs,
                terminated=bool(terminated) and not bool(truncated) if truncated and not terminated else bool(terminated),
            )

        ep_idx = self.current_episode
        self.episode_complete(self._loop_episode_reward)
        mean_recent = float(np.mean(self.rewards_history[-10:]))
        for cb in self.callbacks:
            cb.on_iteration_end(ep_idx, self.best_reward, mean_recent, self)

        self._loop_prev_state = None
        self._loop_prev_action = None
        self._loop_pending_reward = 0.0
        self._loop_episode_reward = 0.0

    def draw(
        self,
        surface: Any,
        pos: tuple[int, int] = (10, 10),
        size: tuple[int, int] = (340, 220),
    ) -> None:
        """Draw live DQN policy network activations, weights, and score curve onto a Pygame surface."""
        from ..Visualization.HUD_Renderer import draw_training_overlay

        model = self.agent.policy_net if self.agent is not None else self.best_model
        draw_training_overlay(surface, model, self.stats, pos=pos, size=size)

    # ------------------------------------------------------------------
    # Classic Environment & Episode Callable Training Loops
    # ------------------------------------------------------------------

    def _should_stop(
        self,
        env: IEnvironment | None,
        local_stop_fn: Callable[[], bool] | None,
    ) -> bool:
        if env is not None and env.should_stop():
            return True
        if self.stop_fn is not None and self.stop_fn():
            return True
        if local_stop_fn is not None and local_stop_fn():
            return True
        return False

    def train_environment_with_result(
        self,
        env: IEnvironment,
        max_steps_per_episode: int = 1000,
        stop_fn: Callable[[], bool] | None = None,
    ) -> TrainingResult:
        """Train directly against a step-based `IEnvironment` (Gym-like interface)."""
        agent = self._require_agent(env)
        if not self.resume_from:
            self.current_episode = 0
            self.best_reward = float("-inf")
            self.best_model = None
            self.rewards_history.clear()
            self.stats.reset()
        self.stats.epsilon = agent.epsilon
        stopped_early = False
        completed_episodes = 0

        for cb in self.callbacks:
            cb.on_training_start(self)

        for ep in range(self.episodes):
            if self._should_stop(env, stop_fn):
                stopped_early = True
                break

            state = env.reset()
            total_reward = 0.0
            done = False
            steps = 0
            interrupted = False

            while not done and steps < max_steps_per_episode:
                if self._should_stop(env, stop_fn):
                    interrupted = True
                    stopped_early = True
                    break
                action = self.get_action(state)
                next_state, reward, terminated, truncated, _ = unpack_step_result(env.step(action))
                self.store_experience(state, action, reward, next_state, terminated)
                state = next_state
                total_reward += reward
                done = terminated or truncated
                steps += 1

            if interrupted:
                break

            completed_episodes += 1
            eval_score = (
                self._evaluate_greedy(env, self.greedy_eval_episodes)
                if self.greedy_eval_episodes > 0
                else None
            )
            self._invoke_on_episode(ep, total_reward, agent.epsilon)
            training_complete = self.episode_complete(total_reward, eval_score=eval_score)
            mean_recent = float(np.mean(self.rewards_history[-10:]))

            should_halt = False
            for cb in self.callbacks:
                if cb.on_iteration_end(ep, self.best_reward, mean_recent, self):
                    should_halt = True
            if should_halt or training_complete or self._should_stop(env, stop_fn):
                stopped_early = should_halt or self._should_stop(env, stop_fn)
                break

        best = self.best_model if completed_episodes > 0 else self.best_model
        if self.save_path and best is not None and completed_episodes > 0:
            save_model(
                best,
                self.save_path,
                best_score=self.best_reward,
                trainer_state={
                    "epsilon": agent.epsilon,
                    "steps_done": agent.steps_done,
                    "current_episode": self.current_episode,
                },
                only_if_better=True,
            )

        result = TrainingResult(
            best_model=best,
            best_score=self.best_reward,
            history=list(self.rewards_history),
            iterations_completed=completed_episodes,
            stopped_early=stopped_early,
        )
        self.last_result = result
        for cb in self.callbacks:
            cb.on_training_end(result, self)
        return result

    def train(
        self,
        target: IEnvironment | Callable[[QLearningTrainer, int], float] | None = None,
        stop_fn: Callable[[], bool] | None = None,
    ) -> Any:
        """Run training against an `IEnvironment` or a custom episode callback `episode_fn(trainer, episode_idx) -> float`."""
        target_obj = target if target is not None else self.env
        if isinstance(target_obj, IEnvironment):
            return self.train_environment_with_result(target_obj, stop_fn=stop_fn).best_model

        if not callable(target_obj):
            raise TypeError(
                "QLearningTrainer.train() requires an `IEnvironment` or a callable `episode_fn(trainer, episode_idx) -> float`."
            )

        agent = self._require_agent(target_obj)
        if not self.resume_from:
            self.current_episode = 0
            self.best_reward = float("-inf")
            self.best_model = None
            self.rewards_history.clear()
            self.stats.reset()
        self.stats.epsilon = agent.epsilon
        stopped_early = False
        completed_episodes = 0

        for cb in self.callbacks:
            cb.on_training_start(self)

        while completed_episodes < self.episodes:
            if self._should_stop(None, stop_fn):
                stopped_early = True
                break
            ep_idx = self.current_episode
            total_reward = float(target_obj(self, ep_idx))
            if self._should_stop(None, stop_fn):
                stopped_early = True
                break

            completed_episodes += 1
            self._invoke_on_episode(ep_idx, total_reward, agent.epsilon)
            training_complete = self.episode_complete(total_reward)
            mean_recent = float(np.mean(self.rewards_history[-10:]))

            should_halt = False
            for cb in self.callbacks:
                if cb.on_iteration_end(ep_idx, self.best_reward, mean_recent, self):
                    should_halt = True

            if training_complete or should_halt or self._should_stop(None, stop_fn):
                stopped_early = should_halt or self._should_stop(None, stop_fn)
                break

        best_model = self.best_model
        if self.save_path and best_model is not None and completed_episodes > 0:
            save_model(
                best_model,
                self.save_path,
                best_score=self.best_reward,
                trainer_state={
                    "epsilon": agent.epsilon,
                    "steps_done": agent.steps_done,
                    "current_episode": self.current_episode,
                },
                only_if_better=True,
            )

        result = TrainingResult(
            best_model=best_model,
            best_score=self.best_reward,
            history=list(self.rewards_history),
            iterations_completed=completed_episodes,
            stopped_early=stopped_early,
        )
        self.last_result = result
        for cb in self.callbacks:
            cb.on_training_end(result, self)
        return best_model


def q_learning_algorithm(
    target: IEnvironment | Callable[[QLearningTrainer, int], float],
    type_model: str = "Pytorch",
    input_size: int | None = None,
    output_size: int | None = None,
    episodes: int = 500,
    lr: float = 1e-3,
    gamma: float = 0.99,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.01,
    epsilon_decay: float = 0.995,
    memory_size: int = 10000,
    batch_size: int = 32,
    target_update: int = 100,
    hidden_sizes: Sequence[int] | None = None,
    activation: str = "relu",
    output_activation: str | None = None,
    record_activations: bool = True,
    double_dqn: bool = True,
    loss_type: str = "mse",
    grad_clip: float | None = 1.0,
    device: str | torch.device | None = None,
    epsilon_decay_mode: str = "episode",
    seed: int | None = None,
    save_path: str | None = None,
    verbose: bool = True,
    stop_fn: Callable[[], bool] | None = None,
    on_episode_fn: Callable[..., Any] | None = None,
) -> Any:
    """Functional Q-Learning entry point accepting an `IEnvironment` or `episode_fn(trainer, episode_idx) -> float`."""
    trainer = QLearningTrainer(
        env=target if isinstance(target, IEnvironment) else None,
        type_model=type_model,
        input_size=input_size,
        output_size=output_size,
        episodes=episodes,
        lr=lr,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_end=epsilon_end,
        epsilon_decay=epsilon_decay,
        memory_size=memory_size,
        batch_size=batch_size,
        target_update=target_update,
        hidden_sizes=hidden_sizes,
        activation=activation,
        output_activation=output_activation,
        record_activations=record_activations,
        double_dqn=double_dqn,
        loss_type=loss_type,
        grad_clip=grad_clip,
        device=device,
        epsilon_decay_mode=epsilon_decay_mode,
        seed=seed,
        save_path=save_path,
        verbose=verbose,
        stop_fn=stop_fn,
        on_episode_fn=on_episode_fn,
    )
    return trainer.train(target, stop_fn=stop_fn)
