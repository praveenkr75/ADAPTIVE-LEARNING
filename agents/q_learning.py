"""Tabular Q-Learning agent with observation discretization for AdaptiveLearn AI."""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np

from environment.learning_env import NUM_ACTIONS, LearningEnv

DEFAULT_Q_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "q_learning_agent.pkl"


class QLearningAgent:
    """Tabular Q-Learning agent with state discretization and epsilon-greedy exploration."""

    def __init__(
        self,
        n_actions: int = NUM_ACTIONS,
        learning_rate: float = 0.12,
        discount_factor: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.997,
        seed: int = 42,
    ) -> None:
        self.n_actions = n_actions
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # Q-table maps discretized state tuple -> numpy array of shape (n_actions,)
        self.q_table: dict[tuple[int, ...], np.ndarray] = {}
        self.training_history: dict[str, list[float]] = {
            "episode_rewards": [],
            "episode_accuracies": [],
            "episode_mastery_gains": [],
            "epsilon_history": [],
        }
        self.training_time_seconds: float = 0.0

    @staticmethod
    def discretize_state(obs: np.ndarray) -> tuple[int, ...]:
        """Discretize the 10-D continuous observation into a compact tabular key.

        Bins the 4 subject masteries into 4 proficiency bands (<0.30, <0.55, <0.78, >=0.78),
        recent accuracy into 3 bands, and challenge balance into 3 bands (2,304 states).
        """
        obs_arr = np.asarray(obs, dtype=np.float32)
        mastery_bins = [0.30, 0.55, 0.78]
        s0 = int(np.digitize(obs_arr[0], mastery_bins))
        s1 = int(np.digitize(obs_arr[1], mastery_bins))
        s2 = int(np.digitize(obs_arr[2], mastery_bins))
        s3 = int(np.digitize(obs_arr[3], mastery_bins))
        acc_bin = int(np.digitize(obs_arr[4], [0.45, 0.75]))
        bal_bin = int(np.digitize(obs_arr[9], [0.40, 0.60]))
        return (s0, s1, s2, s3, acc_bin, bal_bin)

    def _ensure_state(self, state_key: tuple[int, ...]) -> np.ndarray:
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.n_actions, dtype=np.float64)
        return self.q_table[state_key]

    def get_q_values(self, obs: np.ndarray) -> np.ndarray:
        """Return the Q-value vector for a continuous observation."""
        state_key = self.discretize_state(obs)
        return self._ensure_state(state_key).copy()

    def select_action(self, obs: np.ndarray, explore: bool = True) -> int:
        """Select an action using epsilon-greedy (if explore=True) or greedy policy."""
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))

        q_values = self.get_q_values(obs)
        max_q = float(np.max(q_values))
        best_actions = np.flatnonzero(np.isclose(q_values, max_q))
        return int(self.rng.choice(best_actions))

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[int, dict[str, Any]]:
        """Predict an action without exploration by default (for inference/evaluation)."""
        q_values = self.get_q_values(obs)
        action = self.select_action(obs, explore=not deterministic)
        return action, {"q_values": q_values.tolist(), "max_q": float(np.max(q_values))}

    def update(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> float:
        """Perform a single tabular Q-learning TD update and return TD error."""
        state_key = self.discretize_state(obs)
        next_key = self.discretize_state(next_obs)
        q_vals = self._ensure_state(state_key)
        next_q_vals = self._ensure_state(next_key)

        target = float(reward) if done else float(reward) + self.discount_factor * float(np.max(next_q_vals))
        td_error = target - float(q_vals[action])
        q_vals[action] += self.learning_rate * td_error
        return td_error

    def decay_epsilon(self) -> None:
        """Decay exploration rate down to epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def train(
        self,
        env: LearningEnv,
        episodes: int = 2000,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Train the Q-Learning agent on LearningEnv for the specified episodes."""
        train_seed = self.seed if seed is None else seed
        self.rng = np.random.default_rng(train_seed)
        start_time = time.perf_counter()

        rewards_list: list[float] = []
        acc_list: list[float] = []
        gain_list: list[float] = []
        eps_list: list[float] = []

        for ep in range(episodes):
            obs, info = env.reset(seed=train_seed + ep)
            initial_mean = float(np.mean(info["initial_masteries"]))
            done = False
            ep_reward = 0.0
            ep_accs: list[float] = []
            last_mean_mastery = initial_mean

            while not done:
                action = self.select_action(obs, explore=True)
                next_obs, reward, terminated, truncated, step_info = env.step(action)
                done = terminated or truncated
                self.update(obs, action, reward, next_obs, terminated)

                obs = next_obs
                ep_reward += float(reward)
                ep_accs.append(float(step_info["accuracy"]))
                last_mean_mastery = float(step_info["mean_mastery"])

            self.decay_epsilon()
            rewards_list.append(ep_reward)
            acc_list.append(float(np.mean(ep_accs)) if ep_accs else 0.0)
            gain_list.append(last_mean_mastery - initial_mean)
            eps_list.append(float(self.epsilon))

        elapsed = time.perf_counter() - start_time
        self.training_time_seconds += elapsed
        self.training_history["episode_rewards"].extend(rewards_list)
        self.training_history["episode_accuracies"].extend(acc_list)
        self.training_history["episode_mastery_gains"].extend(gain_list)
        self.training_history["epsilon_history"].extend(eps_list)

        tail = min(100, len(rewards_list))
        return {
            "episodes": episodes,
            "seed": train_seed,
            "training_time_seconds": elapsed,
            "mean_reward_last_100": float(np.mean(rewards_list[-tail:])) if tail else 0.0,
            "mean_accuracy_last_100": float(np.mean(acc_list[-tail:])) if tail else 0.0,
            "mean_mastery_gain_last_100": float(np.mean(gain_list[-tail:])) if tail else 0.0,
            "states_visited": len(self.q_table),
            "final_epsilon": float(self.epsilon),
        }

    def save(self, path: str | Path = DEFAULT_Q_MODEL_PATH) -> Path:
        """Save Q-table, hyperparameters, and training history to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_actions": self.n_actions,
            "learning_rate": self.learning_rate,
            "discount_factor": self.discount_factor,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "seed": self.seed,
            "q_table": self.q_table,
            "training_history": self.training_history,
            "training_time_seconds": self.training_time_seconds,
        }
        with target.open("wb") as f:
            pickle.dump(payload, f)
        return target

    @classmethod
    def load(cls, path: str | Path = DEFAULT_Q_MODEL_PATH) -> "QLearningAgent":
        """Load a saved Q-Learning agent from disk."""
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"Q-Learning model file not found: {source}")
        with source.open("rb") as f:
            payload = pickle.load(f)

        agent = cls(
            n_actions=payload["n_actions"],
            learning_rate=payload["learning_rate"],
            discount_factor=payload["discount_factor"],
            epsilon=payload["epsilon"],
            epsilon_min=payload["epsilon_min"],
            epsilon_decay=payload["epsilon_decay"],
            seed=payload["seed"],
        )
        agent.q_table = payload["q_table"]
        agent.training_history = payload.get("training_history", agent.training_history)
        agent.training_time_seconds = float(payload.get("training_time_seconds", 0.0))
        return agent
