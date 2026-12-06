"""Shared reward function for Q-Learning and DQN in AdaptiveLearn AI."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

DIFFICULTY_THRESHOLDS = (0.30, 0.55, 0.80)


@dataclass(frozen=True)
class RewardBreakdown:
    """Detailed decomposition of a single RL step reward."""

    total_reward: float
    mastery_gain_reward: float
    zpd_reward: float
    balance_bonus: float
    difficulty_penalty: float
    completion_bonus: float
    is_too_easy: bool
    is_too_hard: bool


def assess_difficulty_fit(
    mastery_before: float,
    difficulty_idx: int,
    accuracy: float | None = None,
) -> tuple[bool, bool]:
    """Determine whether a recommended difficulty is too easy or too hard."""
    is_too_easy = (
        (difficulty_idx == 0 and mastery_before >= 0.58)
        or (difficulty_idx == 1 and mastery_before >= 0.84)
    )
    is_too_hard = (
        (difficulty_idx == 2 and mastery_before < 0.45)
        or (difficulty_idx == 1 and mastery_before < 0.22)
    )
    if accuracy is not None and accuracy < 0.35 and difficulty_idx > 0 and mastery_before < 0.50:
        is_too_hard = True
    return is_too_easy, is_too_hard


def compute_learning_reward(
    mastery_before: float,
    mastery_after: float,
    accuracy: float,
    difficulty_idx: int,
    consecutive_too_easy: int,
    consecutive_too_hard: int,
    all_masteries_before: np.ndarray,
    all_masteries_after: np.ndarray,
    target_mastery: float = 0.85,
) -> RewardBreakdown:
    """Compute a consistent learning-centered reward.

    Rewards meaningful mastery growth, appropriate challenge in the Zone of
    Proximal Development (ZPD), and balanced subject progression, while penalizing
    recommendations that are consistently too easy or too hard. Accuracy alone
    never yields a positive reward if mastery does not advance or the challenge
    is mismatched.
    """
    mastery_gain = float(mastery_after - mastery_before)
    mastery_gain_reward = 15.0 * mastery_gain

    is_too_easy, is_too_hard = assess_difficulty_fit(mastery_before, difficulty_idx, accuracy)

    zpd_reward = 0.0
    difficulty_penalty = 0.0

    if not is_too_easy and not is_too_hard:
        if accuracy >= 0.50 and mastery_gain > 0.0:
            zpd_reward = 0.40
        elif accuracy >= 0.40:
            zpd_reward = 0.15
    elif is_too_easy:
        difficulty_penalty = -(0.35 + 0.20 * min(max(consecutive_too_easy, 1), 5))
    elif is_too_hard:
        difficulty_penalty = -(0.40 + 0.25 * min(max(consecutive_too_hard, 1), 5))

    min_before = float(np.min(all_masteries_before))
    balance_bonus = 0.0
    if mastery_before <= min_before + 0.12 and mastery_before < target_mastery:
        balance_bonus = 0.15

    completion_bonus = 0.0
    if np.all(all_masteries_after >= target_mastery) and not np.all(
        all_masteries_before >= target_mastery
    ):
        completion_bonus = 3.0

    total_reward = (
        mastery_gain_reward
        + zpd_reward
        + balance_bonus
        + difficulty_penalty
        + completion_bonus
    )

    return RewardBreakdown(
        total_reward=float(total_reward),
        mastery_gain_reward=float(mastery_gain_reward),
        zpd_reward=float(zpd_reward),
        balance_bonus=float(balance_bonus),
        difficulty_penalty=float(difficulty_penalty),
        completion_bonus=float(completion_bonus),
        is_too_easy=is_too_easy,
        is_too_hard=is_too_hard,
    )
