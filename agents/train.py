"""Training orchestration and CLI for Q-Learning and DQN in AdaptiveLearn AI."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from agents.dqn_agent import DEFAULT_DQN_MODEL_PATH, DQNAgentWrapper
from agents.evaluate import DEFAULT_COMPARISON_PATH, compare_algorithms
from agents.q_learning import DEFAULT_Q_MODEL_PATH, QLearningAgent
from data.database import get_connection, initialize_database, utc_now_iso
from environment.learning_env import LearningEnv

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _record_training_run(
    algorithm: str,
    seed: int,
    episodes_or_timesteps: int,
    mean_reward: float,
    std_reward: float | None,
    mean_accuracy: float | None,
    mean_mastery_gain: float | None,
    training_time_seconds: float,
    model_path: str | None,
    metrics: dict[str, Any],
    db_path: str | Path | None = None,
) -> str:
    """Persist a training or evaluation run summary into SQLite."""
    initialize_database(db_path)
    run_uid = f"RUN-{uuid.uuid4().hex[:10].upper()}"
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO training_runs (
                run_uid, algorithm, seed, episodes_or_timesteps,
                mean_reward, std_reward, mean_accuracy, mean_mastery_gain,
                training_time_seconds, model_path, metrics_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_uid,
                algorithm,
                seed,
                episodes_or_timesteps,
                mean_reward,
                std_reward,
                mean_accuracy,
                mean_mastery_gain,
                training_time_seconds,
                model_path,
                json.dumps(metrics),
                utc_now_iso(),
            ),
        )
    return run_uid


def train_q_learning(
    episodes: int = 2000,
    seed: int = 42,
    save_path: str | Path = DEFAULT_Q_MODEL_PATH,
    db_path: str | Path | None = None,
) -> tuple[QLearningAgent, dict[str, Any]]:
    """Train and save a tabular Q-Learning agent, logging results to disk and SQLite."""
    env = LearningEnv(max_steps=30)
    agent = QLearningAgent(seed=seed)
    summary = agent.train(env=env, episodes=episodes, seed=seed)
    saved_path = agent.save(save_path)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    history_path = RESULTS_DIR / "q_learning_history.json"
    history_path.write_text(
        json.dumps(
            {
                "summary": summary,
                "training_history": agent.training_history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    rewards = agent.training_history["episode_rewards"]
    tail = rewards[-min(100, len(rewards)) :] if rewards else [0.0]
    run_uid = _record_training_run(
        algorithm="q_learning",
        seed=seed,
        episodes_or_timesteps=episodes,
        mean_reward=summary["mean_reward_last_100"],
        std_reward=float(np.std(tail)),
        mean_accuracy=summary["mean_accuracy_last_100"],
        mean_mastery_gain=summary["mean_mastery_gain_last_100"],
        training_time_seconds=summary["training_time_seconds"],
        model_path=str(saved_path),
        metrics=summary,
        db_path=db_path,
    )
    summary["run_uid"] = run_uid
    summary["model_path"] = str(saved_path)
    return agent, summary


def train_dqn(
    total_timesteps: int = 25_000,
    seed: int = 42,
    save_path: str | Path = DEFAULT_DQN_MODEL_PATH,
    db_path: str | Path | None = None,
) -> tuple[DQNAgentWrapper, dict[str, Any]]:
    """Train and save an SB3 DQN agent, logging results to disk and SQLite."""
    env = LearningEnv(max_steps=30)
    agent = DQNAgentWrapper(env=env, seed=seed)
    summary = agent.train(total_timesteps=total_timesteps, seed=seed)
    saved_path = agent.save(save_path)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    history_path = RESULTS_DIR / "dqn_history.json"
    history_path.write_text(
        json.dumps(
            {
                "summary": summary,
                "training_history": agent.training_history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    rewards = agent.training_history["episode_rewards"]
    tail = rewards[-min(100, len(rewards)) :] if rewards else [0.0]
    run_uid = _record_training_run(
        algorithm="dqn",
        seed=seed,
        episodes_or_timesteps=total_timesteps,
        mean_reward=summary["mean_reward_last_100"],
        std_reward=float(np.std(tail)),
        mean_accuracy=summary["mean_accuracy_last_100"],
        mean_mastery_gain=summary["mean_mastery_gain_last_100"],
        training_time_seconds=summary["training_time_seconds"],
        model_path=str(saved_path),
        metrics=summary,
        db_path=db_path,
    )
    summary["run_uid"] = run_uid
    summary["model_path"] = str(saved_path)
    return agent, summary


def train_and_compare_all(
    q_episodes: int = 2000,
    dqn_timesteps: int = 25_000,
    train_seed: int = 42,
    eval_seeds: tuple[int, ...] = (101, 202, 303),
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train both Q-Learning and DQN, then evaluate both against a random baseline."""
    q_agent, q_summary = train_q_learning(
        episodes=q_episodes, seed=train_seed, db_path=db_path
    )
    dqn_agent, dqn_summary = train_dqn(
        total_timesteps=dqn_timesteps, seed=train_seed, db_path=db_path
    )
    comparison = compare_algorithms(
        q_agent=q_agent,
        dqn_agent=dqn_agent,
        seeds=eval_seeds,
        episodes_per_profile=5,
        output_path=DEFAULT_COMPARISON_PATH,
    )
    return {
        "q_learning": q_summary,
        "dqn": dqn_summary,
        "comparison": comparison,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AdaptiveLearn AI RL agents.")
    parser.add_argument(
        "--algo",
        choices=["all", "q_learning", "dqn", "evaluate"],
        default="all",
        help="Which pipeline stage to run.",
    )
    parser.add_argument("--episodes", type=int, default=2000, help="Q-Learning training episodes.")
    parser.add_argument("--timesteps", type=int, default=25000, help="DQN training timesteps.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for training.")
    args = parser.parse_args()

    initialize_database()

    if args.algo == "q_learning":
        _, summary = train_q_learning(episodes=args.episodes, seed=args.seed)
        print("Q-Learning training complete:", json.dumps(summary, indent=2))
    elif args.algo == "dqn":
        _, summary = train_dqn(total_timesteps=args.timesteps, seed=args.seed)
        print("DQN training complete:", json.dumps(summary, indent=2))
    elif args.algo == "evaluate":
        q_agent = QLearningAgent.load() if DEFAULT_Q_MODEL_PATH.exists() else None
        dqn_agent = DQNAgentWrapper.load() if DEFAULT_DQN_MODEL_PATH.exists() else None
        comp = compare_algorithms(q_agent=q_agent, dqn_agent=dqn_agent)
        print("Evaluation complete:", json.dumps(comp, indent=2))
    else:
        res = train_and_compare_all(
            q_episodes=args.episodes,
            dqn_timesteps=args.timesteps,
            train_seed=args.seed,
        )
        print("Training and evaluation complete:")
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
