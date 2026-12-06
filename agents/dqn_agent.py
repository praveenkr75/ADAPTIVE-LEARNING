"""Deep Q-Network (DQN) agent wrapper using Stable-Baselines3 and PyTorch."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from environment.learning_env import LearningEnv

DEFAULT_DQN_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "dqn_agent.zip"
DEFAULT_TB_LOG_DIR = Path(__file__).resolve().parent.parent / "models" / "tensorboard"


class EpisodeMetricsCallback(BaseCallback):
    """Collect per-episode reward, quiz accuracy, and mastery gain during SB3 DQN training."""

    def __init__(self) -> None:
        super().__init__()
        self.episode_rewards: list[float] = []
        self.episode_accuracies: list[float] = []
        self.episode_mastery_gains: list[float] = []
        self._current_reward: float = 0.0
        self._current_accs: list[float] = []
        self._initial_mastery: float | None = None

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        rewards = self.locals.get("rewards", [])
        dones = self.locals.get("dones", [])

        if len(rewards) > 0:
            self._current_reward += float(rewards[0])

        if len(infos) > 0:
            info = infos[0]
            if "accuracy" in info:
                self._current_accs.append(float(info["accuracy"]))
            if self._initial_mastery is None and "initial_mean_mastery" in info:
                self._initial_mastery = float(info["initial_mean_mastery"])

            if len(dones) > 0 and bool(dones[0]):
                self.episode_rewards.append(self._current_reward)
                self.episode_accuracies.append(
                    float(np.mean(self._current_accs)) if self._current_accs else 0.0
                )
                end_mastery = float(info.get("mean_mastery", 0.0))
                start_m = self._initial_mastery if self._initial_mastery is not None else end_mastery
                self.episode_mastery_gains.append(end_mastery - start_m)
                self._current_reward = 0.0
                self._current_accs = []
                self._initial_mastery = None
        return True


class DQNAgentWrapper:
    """Wrapper around Stable-Baselines3 DQN with consistent train/save/load/predict API."""

    def __init__(
        self,
        env: LearningEnv | None = None,
        learning_rate: float = 5e-4,
        buffer_size: int = 20_000,
        learning_starts: int = 500,
        batch_size: int = 64,
        gamma: float = 0.95,
        target_update_interval: int = 250,
        exploration_fraction: float = 0.35,
        exploration_initial_eps: float = 1.0,
        exploration_final_eps: float = 0.05,
        hidden_layers: tuple[int, int] = (128, 128),
        seed: int = 42,
        tensorboard_log: str | Path | None = DEFAULT_TB_LOG_DIR,
    ) -> None:
        self.seed = seed
        self.env = env if env is not None else LearningEnv()
        self.monitored_env = Monitor(self.env)
        self.tb_log_dir = str(tensorboard_log) if tensorboard_log is not None else None
        if self.tb_log_dir:
            Path(self.tb_log_dir).mkdir(parents=True, exist_ok=True)

        self.model = DQN(
            policy="MlpPolicy",
            env=self.monitored_env,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            learning_starts=learning_starts,
            batch_size=batch_size,
            gamma=gamma,
            target_update_interval=target_update_interval,
            train_freq=4,
            gradient_steps=1,
            exploration_fraction=exploration_fraction,
            exploration_initial_eps=exploration_initial_eps,
            exploration_final_eps=exploration_final_eps,
            policy_kwargs={"net_arch": list(hidden_layers)},
            tensorboard_log=self.tb_log_dir,
            seed=seed,
            verbose=0,
        )
        self.training_history: dict[str, list[float]] = {
            "episode_rewards": [],
            "episode_accuracies": [],
            "episode_mastery_gains": [],
        }
        self.training_time_seconds: float = 0.0

    def train(
        self,
        total_timesteps: int = 25_000,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Train the SB3 DQN model and store episode training metrics."""
        if seed is not None:
            self.seed = seed
            self.model.set_random_seed(seed)

        callback = EpisodeMetricsCallback()
        start_time = time.perf_counter()
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            tb_log_name=f"dqn_seed_{self.seed}",
            reset_num_timesteps=False,
        )
        elapsed = time.perf_counter() - start_time
        self.training_time_seconds += elapsed

        self.training_history["episode_rewards"].extend(callback.episode_rewards)
        self.training_history["episode_accuracies"].extend(callback.episode_accuracies)
        self.training_history["episode_mastery_gains"].extend(callback.episode_mastery_gains)

        rewards = callback.episode_rewards
        tail = min(100, len(rewards))
        return {
            "total_timesteps": total_timesteps,
            "episodes_completed": len(rewards),
            "seed": self.seed,
            "training_time_seconds": elapsed,
            "mean_reward_last_100": float(np.mean(rewards[-tail:])) if tail else 0.0,
            "mean_accuracy_last_100": (
                float(np.mean(callback.episode_accuracies[-tail:])) if tail else 0.0
            ),
            "mean_mastery_gain_last_100": (
                float(np.mean(callback.episode_mastery_gains[-tail:])) if tail else 0.0
            ),
        }

    def get_q_values(self, obs: np.ndarray) -> np.ndarray:
        """Compute predicted Q-values for all 12 actions from the PyTorch Q-network."""
        obs_arr = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        with torch.no_grad():
            obs_tensor = torch.as_tensor(obs_arr, device=self.model.device)
            q_vals = self.model.q_net(obs_tensor).cpu().numpy().flatten()
        return q_vals

    def predict(
        self, obs: np.ndarray, deterministic: bool = True
    ) -> tuple[int, dict[str, Any]]:
        """Predict an action using the trained DQN policy."""
        obs_arr = np.asarray(obs, dtype=np.float32)
        action, _ = self.model.predict(obs_arr, deterministic=deterministic)
        q_values = self.get_q_values(obs_arr)
        return int(action), {
            "q_values": q_values.tolist(),
            "max_q": float(np.max(q_values)),
        }

    def save(self, path: str | Path = DEFAULT_DQN_MODEL_PATH) -> Path:
        """Save the SB3 DQN model and accompanying training metadata."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(target))

        meta_path = target.with_suffix(".meta.json")
        meta = {
            "seed": self.seed,
            "training_time_seconds": self.training_time_seconds,
            "training_history": self.training_history,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(
        cls,
        path: str | Path = DEFAULT_DQN_MODEL_PATH,
        env: LearningEnv | None = None,
    ) -> "DQNAgentWrapper":
        """Load a saved SB3 DQN model and its training metadata."""
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"DQN model file not found: {source}")

        wrapper = cls.__new__(cls)
        wrapper.env = env if env is not None else LearningEnv()
        wrapper.monitored_env = Monitor(wrapper.env)
        wrapper.tb_log_dir = None
        wrapper.model = DQN.load(str(source), env=wrapper.monitored_env)
        wrapper.seed = 42
        wrapper.training_time_seconds = 0.0
        wrapper.training_history = {
            "episode_rewards": [],
            "episode_accuracies": [],
            "episode_mastery_gains": [],
        }

        meta_path = source.with_suffix(".meta.json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            wrapper.seed = int(meta.get("seed", 42))
            wrapper.training_time_seconds = float(meta.get("training_time_seconds", 0.0))
            wrapper.training_history = meta.get("training_history", wrapper.training_history)

        return wrapper
