"""Tests for Gymnasium RL environment, observation bounds, actions, and rewards."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env as gym_check_env
from stable_baselines3.common.env_checker import check_env as sb3_check_env

from environment.learning_env import NUM_ACTIONS, LearningEnv, action_to_pair, pair_to_action
from environment.reward import compute_learning_reward


def test_gymnasium_and_sb3_env_checks() -> None:
    env = LearningEnv(max_steps=20)
    gym_check_env(env, skip_render_check=True)
    sb3_check_env(env, warn=True)


def test_observation_space_and_action_validity() -> None:
    env = LearningEnv(max_steps=15)
    obs, info = env.reset(seed=42, options={"profile": "balanced_beginner"})
    assert obs.shape == (10,)
    assert obs.dtype == np.float32
    assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
    assert env.action_space.n == 12
    assert "initial_masteries" in info

    for action in range(NUM_ACTIONS):
        subj_idx, diff_idx = action_to_pair(action)
        assert pair_to_action(subj_idx, diff_idx) == action

    with pytest.raises(ValueError):
        action_to_pair(12)
    with pytest.raises(ValueError):
        env.step(-1)


def test_reward_function_penalizes_mismatches_and_rewards_mastery_gain() -> None:
    all_before = np.array([0.85, 0.40, 0.40, 0.40], dtype=np.float32)

    # Accuracy=1.0 on Easy when mastery is already 0.85 yields near-zero gain -> negative reward!
    too_easy_reward = compute_learning_reward(
        mastery_before=0.85,
        mastery_after=0.855,
        accuracy=1.0,
        difficulty_idx=0,
        consecutive_too_easy=2,
        consecutive_too_hard=0,
        all_masteries_before=all_before,
        all_masteries_after=np.array([0.855, 0.40, 0.40, 0.40], dtype=np.float32),
    )
    assert too_easy_reward.is_too_easy is True
    assert too_easy_reward.total_reward < 0.0

    # Consistently too hard receives escalating penalty
    too_hard_1 = compute_learning_reward(
        mastery_before=0.20,
        mastery_after=0.20,
        accuracy=0.2,
        difficulty_idx=2,
        consecutive_too_easy=0,
        consecutive_too_hard=1,
        all_masteries_before=all_before,
        all_masteries_after=all_before,
    )
    too_hard_3 = compute_learning_reward(
        mastery_before=0.20,
        mastery_after=0.20,
        accuracy=0.2,
        difficulty_idx=2,
        consecutive_too_easy=0,
        consecutive_too_hard=3,
        all_masteries_before=all_before,
        all_masteries_after=all_before,
    )
    assert too_hard_1.is_too_hard is True
    assert too_hard_3.total_reward < too_hard_1.total_reward

    # ZPD match with meaningful mastery gain yields strong positive reward
    zpd_reward = compute_learning_reward(
        mastery_before=0.40,
        mastery_after=0.50,
        accuracy=0.80,
        difficulty_idx=1,
        consecutive_too_easy=0,
        consecutive_too_hard=0,
        all_masteries_before=all_before,
        all_masteries_after=np.array([0.85, 0.50, 0.40, 0.40], dtype=np.float32),
    )
    assert zpd_reward.is_too_easy is False
    assert zpd_reward.is_too_hard is False
    assert zpd_reward.total_reward > 1.5


def test_environment_truncation_and_termination() -> None:
    env_trunc = LearningEnv(max_steps=5)
    env_trunc.reset(seed=1, options={"profile": "balanced_beginner"})
    truncated = False
    for _ in range(5):
        _, _, terminated, truncated, _ = env_trunc.step(0)
    assert terminated is False
    assert truncated is True

    env_term = LearningEnv(max_steps=20, target_mastery=0.85)
    env_term.reset(seed=1, options={"initial_masteries": [0.86, 0.86, 0.86, 0.86]})
    _, _, terminated, _, _ = env_term.step(2)
    assert terminated is True
