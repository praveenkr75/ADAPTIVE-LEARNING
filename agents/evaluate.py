"""Controlled multi-seed evaluation and comparison across Q-Learning, DQN, and Random."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from environment.learning_env import NUM_ACTIONS, SYNTHETIC_PROFILES, LearningEnv

DEFAULT_COMPARISON_PATH = (
    Path(__file__).resolve().parent.parent / "results" / "comparison_results.json"
)


class PolicyProtocol(Protocol):
    def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[int, dict[str, Any]]:
        ...


class RandomPolicy:
    """Uniform random recommendation baseline."""

    def __init__(self, seed: int = 42, n_actions: int = NUM_ACTIONS) -> None:
        self.rng = np.random.default_rng(seed)
        self.n_actions = n_actions

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[int, dict[str, Any]]:
        return int(self.rng.integers(0, self.n_actions)), {}


def evaluate_policy(
    policy: PolicyProtocol,
    seeds: list[int] | tuple[int, ...] = (101, 202, 303),
    episodes_per_profile: int = 5,
    max_steps: int = 30,
    training_time_seconds: float = 0.0,
) -> dict[str, Any]:
    """Evaluate a policy on identical held-out synthetic student profiles across multiple seeds.

    Metrics computed:
        - mean_reward / std_reward: Average episode cumulative reward & variability
        - mean_accuracy / std_accuracy: Average simulated quiz accuracy
        - mean_mastery_gain / std_mastery_gain: Average net subject mastery improvement
        - recommendation_quality: Fraction of steps in Zone of Proximal Development (not too easy/hard)
        - learning_consistency: Fraction of episodes achieving positive mastery gain >= 0.25
        - mastery_completion_rate: Fraction of episodes reaching target mastery on all subjects
    """
    profile_names = list(SYNTHETIC_PROFILES.keys()) + ["synthetic_random"]

    all_rewards: list[float] = []
    all_accuracies: list[float] = []
    all_gains: list[float] = []
    all_zpd_rates: list[float] = []
    all_completed: list[float] = []
    per_profile_summary: dict[str, dict[str, float]] = {}

    for profile in profile_names:
        prof_rewards: list[float] = []
        prof_accs: list[float] = []
        prof_gains: list[float] = []
        prof_zpd: list[float] = []

        env_profile = None if profile == "synthetic_random" else profile
        env = LearningEnv(max_steps=max_steps, profile=env_profile)

        for seed in seeds:
            for ep_idx in range(episodes_per_profile):
                ep_seed = int(seed * 100 + ep_idx)
                obs, info = env.reset(seed=ep_seed)
                initial_mean = float(np.mean(info["initial_masteries"]))
                done = False
                ep_reward = 0.0
                ep_accs: list[float] = []
                zpd_hits = 0
                steps = 0
                last_mean = initial_mean
                terminated = False

                while not done:
                    action, _ = policy.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, step_info = env.step(action)
                    done = terminated or truncated
                    steps += 1
                    ep_reward += float(reward)
                    ep_accs.append(float(step_info["accuracy"]))
                    if not step_info["is_too_easy"] and not step_info["is_too_hard"]:
                        zpd_hits += 1
                    last_mean = float(step_info["mean_mastery"])

                gain = last_mean - initial_mean
                zpd_rate = zpd_hits / max(steps, 1)
                mean_ep_acc = float(np.mean(ep_accs)) if ep_accs else 0.0

                prof_rewards.append(ep_reward)
                prof_accs.append(mean_ep_acc)
                prof_gains.append(gain)
                prof_zpd.append(zpd_rate)

                all_rewards.append(ep_reward)
                all_accuracies.append(mean_ep_acc)
                all_gains.append(gain)
                all_zpd_rates.append(zpd_rate)
                all_completed.append(1.0 if terminated else 0.0)

        per_profile_summary[profile] = {
            "mean_reward": float(np.mean(prof_rewards)),
            "mean_accuracy": float(np.mean(prof_accs)),
            "mean_mastery_gain": float(np.mean(prof_gains)),
            "recommendation_quality": float(np.mean(prof_zpd)),
        }

    rewards_arr = np.array(all_rewards, dtype=np.float64)
    gains_arr = np.array(all_gains, dtype=np.float64)
    accs_arr = np.array(all_accuracies, dtype=np.float64)
    zpd_arr = np.array(all_zpd_rates, dtype=np.float64)

    # Learning consistency combines low reward dispersion with reliable positive mastery gain
    consistent_episodes = float(np.mean(gains_arr >= 0.25))

    return {
        "episodes_evaluated": len(all_rewards),
        "seeds": list(seeds),
        "mean_reward": float(np.mean(rewards_arr)),
        "std_reward": float(np.std(rewards_arr)),
        "mean_accuracy": float(np.mean(accs_arr)),
        "std_accuracy": float(np.std(accs_arr)),
        "mean_mastery_gain": float(np.mean(gains_arr)),
        "std_mastery_gain": float(np.std(gains_arr)),
        "recommendation_quality": float(np.mean(zpd_arr)),
        "std_recommendation_quality": float(np.std(zpd_arr)),
        "learning_consistency": consistent_episodes,
        "mastery_completion_rate": float(np.mean(all_completed)),
        "training_time_seconds": float(training_time_seconds),
        "per_profile": per_profile_summary,
    }


def compare_algorithms(
    q_agent: PolicyProtocol | None = None,
    dqn_agent: PolicyProtocol | None = None,
    seeds: list[int] | tuple[int, ...] = (101, 202, 303),
    episodes_per_profile: int = 5,
    output_path: str | Path = DEFAULT_COMPARISON_PATH,
) -> dict[str, Any]:
    """Run controlled evaluation across Q-Learning, DQN, and Random baseline."""
    results: dict[str, Any] = {
        "note": "Evaluated on controlled synthetic student profiles (not real student outcomes).",
        "seeds": list(seeds),
        "algorithms": {},
    }

    baseline = RandomPolicy(seed=seeds[0])
    results["algorithms"]["random_baseline"] = evaluate_policy(
        baseline,
        seeds=seeds,
        episodes_per_profile=episodes_per_profile,
        training_time_seconds=0.0,
    )

    if q_agent is not None:
        q_time = float(getattr(q_agent, "training_time_seconds", 0.0))
        results["algorithms"]["q_learning"] = evaluate_policy(
            q_agent,
            seeds=seeds,
            episodes_per_profile=episodes_per_profile,
            training_time_seconds=q_time,
        )

    if dqn_agent is not None:
        dqn_time = float(getattr(dqn_agent, "training_time_seconds", 0.0))
        results["algorithms"]["dqn"] = evaluate_policy(
            dqn_agent,
            seeds=seeds,
            episodes_per_profile=episodes_per_profile,
            training_time_seconds=dqn_time,
        )

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
