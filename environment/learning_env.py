"""Gymnasium-compatible reinforcement learning environment for AdaptiveLearn AI."""

from __future__ import annotations

from typing import Any
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from environment.reward import (
    DIFFICULTY_THRESHOLDS,
    assess_difficulty_fit,
    compute_learning_reward,
)

SUBJECTS: tuple[str, ...] = (
    "Python Programming",
    "Mathematics",
    "Machine Learning",
    "Computer Science",
)
DIFFICULTIES: tuple[str, ...] = ("Easy", "Medium", "Hard")
NUM_SUBJECTS = len(SUBJECTS)
NUM_DIFFICULTIES = len(DIFFICULTIES)
NUM_ACTIONS = NUM_SUBJECTS * NUM_DIFFICULTIES  # 12 discrete actions

SYNTHETIC_PROFILES: dict[str, dict[str, Any]] = {
    "balanced_beginner": {
        "initial_mastery": [0.22, 0.20, 0.18, 0.22],
        "learning_rates": [1.0, 0.95, 0.90, 1.0],
    },
    "math_struggler": {
        "initial_mastery": [0.45, 0.15, 0.25, 0.40],
        "learning_rates": [1.05, 0.80, 0.90, 1.0],
    },
    "ml_novice": {
        "initial_mastery": [0.60, 0.50, 0.15, 0.52],
        "learning_rates": [1.0, 1.0, 0.95, 1.0],
    },
    "advanced_learner": {
        "initial_mastery": [0.68, 0.62, 0.58, 0.64],
        "learning_rates": [1.1, 1.05, 1.05, 1.1],
    },
}


def action_to_pair(action: int) -> tuple[int, int]:
    """Convert discrete action (0..11) to (subject_idx, difficulty_idx)."""
    action_int = int(action)
    if not 0 <= action_int < NUM_ACTIONS:
        raise ValueError(f"Action must be in 0..{NUM_ACTIONS - 1}, got {action}")
    return action_int // NUM_DIFFICULTIES, action_int % NUM_DIFFICULTIES


def pair_to_action(subject_idx: int, difficulty_idx: int) -> int:
    """Convert (subject_idx, difficulty_idx) to discrete action (0..11)."""
    if not 0 <= subject_idx < NUM_SUBJECTS:
        raise ValueError(f"Invalid subject_idx: {subject_idx}")
    if not 0 <= difficulty_idx < NUM_DIFFICULTIES:
        raise ValueError(f"Invalid difficulty_idx: {difficulty_idx}")
    return subject_idx * NUM_DIFFICULTIES + difficulty_idx


def action_label(action: int) -> str:
    """Return human-readable label for a discrete action."""
    subj_idx, diff_idx = action_to_pair(action)
    return f"{SUBJECTS[subj_idx]} ({DIFFICULTIES[diff_idx]})"


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0))))


class LearningEnv(gym.Env):
    """Custom Gymnasium environment simulating multi-subject adaptive learning.

    Observation vector (10 floats in [0.0, 1.0]):
        0..3 : Mastery score for Python, Mathematics, ML, Computer Science
        4    : Recent quiz accuracy
        5    : Previous learning performance (rolling EMA of quiz accuracy)
        6    : Difficulty history (rolling average normalized difficulty)
        7    : Last recommended difficulty (0.0=Easy, 0.5=Medium, 1.0=Hard)
        8    : Learning progress (mean mastery gain / target progress)
        9    : Challenge balance (0.5=balanced, <0.5=too easy, >0.5=too hard)
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        max_steps: int = 30,
        target_mastery: float = 0.85,
        profile: str | None = None,
        questions_per_step: int = 5,
    ) -> None:
        super().__init__()
        self.max_steps = max_steps
        self.target_mastery = target_mastery
        self.default_profile = profile
        self.questions_per_step = questions_per_step

        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(10,),
            dtype=np.float32,
        )

        self.masteries = np.zeros(NUM_SUBJECTS, dtype=np.float32)
        self.initial_masteries = np.zeros(NUM_SUBJECTS, dtype=np.float32)
        self.learning_rates = np.ones(NUM_SUBJECTS, dtype=np.float32)
        self.recent_accuracy: float = 0.5
        self.prev_performance: float = 0.5
        self.difficulty_history: list[float] = []
        self.last_difficulty_norm: float = 0.5
        self.challenge_balance: float = 0.5
        self.current_step: int = 0
        self.consecutive_too_easy: int = 0
        self.consecutive_too_hard: int = 0
        self.active_profile: str = "random"

    def _get_obs(self) -> np.ndarray:
        avg_diff = (
            float(np.mean(self.difficulty_history[-5:]))
            if self.difficulty_history
            else 0.5
        )
        initial_mean = float(np.mean(self.initial_masteries))
        current_mean = float(np.mean(self.masteries))
        denom = max(self.target_mastery - initial_mean, 0.05)
        progress = float(np.clip((current_mean - initial_mean) / denom, 0.0, 1.0))

        obs = np.array(
            [
                float(self.masteries[0]),
                float(self.masteries[1]),
                float(self.masteries[2]),
                float(self.masteries[3]),
                float(np.clip(self.recent_accuracy, 0.0, 1.0)),
                float(np.clip(self.prev_performance, 0.0, 1.0)),
                float(np.clip(avg_diff, 0.0, 1.0)),
                float(np.clip(self.last_difficulty_norm, 0.0, 1.0)),
                progress,
                float(np.clip(self.challenge_balance, 0.0, 1.0)),
            ],
            dtype=np.float32,
        )
        return np.clip(obs, 0.0, 1.0)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        profile_name = (
            options.get("profile")
            if options and "profile" in options
            else self.default_profile
        )

        if profile_name and profile_name in SYNTHETIC_PROFILES:
            cfg = SYNTHETIC_PROFILES[profile_name]
            jitter = self.np_random.uniform(-0.04, 0.04, size=NUM_SUBJECTS)
            self.masteries = np.clip(
                np.array(cfg["initial_mastery"], dtype=np.float32) + jitter,
                0.05,
                0.80,
            ).astype(np.float32)
            self.learning_rates = np.array(cfg["learning_rates"], dtype=np.float32)
            self.active_profile = profile_name
        elif options and "initial_masteries" in options:
            self.masteries = np.clip(
                np.array(options["initial_masteries"], dtype=np.float32),
                0.05,
                0.95,
            ).astype(np.float32)
            self.learning_rates = np.ones(NUM_SUBJECTS, dtype=np.float32)
            self.active_profile = "custom"
        else:
            # Sample diverse synthetic student states for broad RL generalization
            self.masteries = self.np_random.uniform(
                0.12, 0.65, size=NUM_SUBJECTS
            ).astype(np.float32)
            self.learning_rates = self.np_random.uniform(
                0.85, 1.15, size=NUM_SUBJECTS
            ).astype(np.float32)
            self.active_profile = "synthetic_random"

        self.initial_masteries = self.masteries.copy()
        mean_m = float(np.mean(self.masteries))
        self.recent_accuracy = float(np.clip(0.35 + 0.5 * mean_m, 0.1, 0.9))
        self.prev_performance = self.recent_accuracy
        self.difficulty_history = []
        self.last_difficulty_norm = 0.0 if mean_m < 0.35 else (0.5 if mean_m < 0.65 else 1.0)
        self.challenge_balance = 0.5
        self.current_step = 0
        self.consecutive_too_easy = 0
        self.consecutive_too_hard = 0

        obs = self._get_obs()
        info = {
            "profile": self.active_profile,
            "initial_masteries": self.initial_masteries.tolist(),
        }
        return obs, info

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        subj_idx, diff_idx = action_to_pair(action)
        self.current_step += 1

        all_before = self.masteries.copy()
        mastery_before = float(self.masteries[subj_idx])
        diff_threshold = DIFFICULTY_THRESHOLDS[diff_idx]
        lr = float(self.learning_rates[subj_idx])

        # Simulate student quiz performance via logistic IRT response model
        logit = (mastery_before - diff_threshold) * 5.2 + 0.45
        p_correct = _sigmoid(logit)
        n_correct = int(self.np_random.binomial(self.questions_per_step, p_correct))
        accuracy = float(n_correct / self.questions_per_step)

        # Assess difficulty appropriateness before updating counters
        too_easy, too_hard = assess_difficulty_fit(mastery_before, diff_idx, accuracy)
        if too_easy:
            self.consecutive_too_easy += 1
            self.consecutive_too_hard = 0
            self.challenge_balance = max(0.0, self.challenge_balance - 0.15)
        elif too_hard:
            self.consecutive_too_hard += 1
            self.consecutive_too_easy = 0
            self.challenge_balance = min(1.0, self.challenge_balance + 0.15)
        else:
            self.consecutive_too_easy = 0
            self.consecutive_too_hard = 0
            self.challenge_balance = 0.5 * self.challenge_balance + 0.5 * 0.5

        # Update mastery based on challenge match + quiz success
        if too_easy:
            # Minimal growth when material is already mastered
            delta = 0.006 * lr * accuracy
        elif too_hard:
            # Struggling on overly hard material produces little mastery gain
            delta = (0.025 * accuracy - 0.01) * lr
        else:
            # Zone of Proximal Development: meaningful mastery gain
            difficulty_multiplier = 0.85 + 0.30 * diff_idx
            delta = lr * difficulty_multiplier * (0.04 + 0.09 * accuracy)

        mastery_after = float(np.clip(mastery_before + delta, 0.0, 1.0))
        self.masteries[subj_idx] = mastery_after

        reward_info = compute_learning_reward(
            mastery_before=mastery_before,
            mastery_after=mastery_after,
            accuracy=accuracy,
            difficulty_idx=diff_idx,
            consecutive_too_easy=self.consecutive_too_easy,
            consecutive_too_hard=self.consecutive_too_hard,
            all_masteries_before=all_before,
            all_masteries_after=self.masteries,
            target_mastery=self.target_mastery,
        )

        # Update performance & difficulty history
        self.prev_performance = 0.7 * self.prev_performance + 0.3 * self.recent_accuracy
        self.recent_accuracy = accuracy
        self.last_difficulty_norm = float(diff_idx / 2.0)
        self.difficulty_history.append(self.last_difficulty_norm)

        terminated = bool(np.all(self.masteries >= self.target_mastery))
        truncated = bool(not terminated and self.current_step >= self.max_steps)

        obs = self._get_obs()
        info = {
            "subject": SUBJECTS[subj_idx],
            "difficulty": DIFFICULTIES[diff_idx],
            "action_id": int(action),
            "accuracy": accuracy,
            "mastery_before": mastery_before,
            "mastery_after": mastery_after,
            "mastery_gain": mastery_after - mastery_before,
            "mean_mastery": float(np.mean(self.masteries)),
            "initial_mean_mastery": float(np.mean(self.initial_masteries)),
            "is_too_easy": reward_info.is_too_easy,
            "is_too_hard": reward_info.is_too_hard,
            "reward_breakdown": {
                "mastery_gain_reward": reward_info.mastery_gain_reward,
                "zpd_reward": reward_info.zpd_reward,
                "balance_bonus": reward_info.balance_bonus,
                "difficulty_penalty": reward_info.difficulty_penalty,
                "completion_bonus": reward_info.completion_bonus,
            },
        }
        return obs, reward_info.total_reward, terminated, truncated, info
