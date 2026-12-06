"""Tests for Q-Learning, DQN, evaluation, and personalized recommendation engine."""

from pathlib import Path

import numpy as np

from agents.dqn_agent import DQNAgentWrapper
from agents.evaluate import compare_algorithms
from agents.q_learning import QLearningAgent
from data.database import initialize_database
from environment.learning_env import LearningEnv
from services.authentication import register_student
from services.quiz_service import get_quiz_questions, submit_quiz_attempt
from services.recommendation import (
    build_student_observation,
    compare_agent_recommendations,
    generate_recommendation,
)


def test_q_learning_updates_save_and_load(tmp_path: Path) -> None:
    env = LearningEnv(max_steps=15)
    agent = QLearningAgent(seed=7)

    obs, _ = env.reset(seed=7)
    next_obs, reward, terminated, _, _ = env.step(1)
    before_q = agent.get_q_values(obs)[1]
    agent.update(obs, 1, reward, next_obs, terminated)
    after_q = agent.get_q_values(obs)[1]
    assert after_q != before_q or reward == 0.0

    summary = agent.train(env, episodes=30, seed=7)
    assert summary["episodes"] == 30
    assert len(agent.training_history["episode_rewards"]) == 30

    model_path = tmp_path / "q_test.pkl"
    agent.save(model_path)
    loaded = QLearningAgent.load(model_path)
    action1, meta1 = agent.predict(obs, deterministic=True)
    action2, meta2 = loaded.predict(obs, deterministic=True)
    assert action1 == action2
    assert np.allclose(meta1["q_values"], meta2["q_values"])


def test_dqn_initialization_train_save_and_load(tmp_path: Path) -> None:
    env = LearningEnv(max_steps=15)
    agent = DQNAgentWrapper(
        env=env,
        learning_starts=50,
        batch_size=32,
        hidden_layers=(128, 128),
        seed=11,
        tensorboard_log=None,
    )
    summary = agent.train(total_timesteps=250, seed=11)
    assert summary["total_timesteps"] == 250

    obs, _ = env.reset(seed=11)
    action1, meta1 = agent.predict(obs, deterministic=True)
    assert 0 <= action1 < 12
    assert len(meta1["q_values"]) == 12

    dqn_path = tmp_path / "dqn_test.zip"
    agent.save(dqn_path)
    loaded = DQNAgentWrapper.load(dqn_path)
    action2, meta2 = loaded.predict(obs, deterministic=True)
    assert action1 == action2
    assert np.allclose(meta1["q_values"], meta2["q_values"], atol=1e-5)


def test_recommendation_generation_and_comparison(tmp_path: Path) -> None:
    db = tmp_path / "rec_test.db"
    initialize_database(db)
    student = register_student("rec_user", "Rec User", "rec@example.com", "Pass1234", db_path=db)

    env = LearningEnv(max_steps=15)
    q_agent = QLearningAgent(seed=5)
    q_agent.train(env, episodes=25, seed=5)
    q_path = tmp_path / "q.pkl"
    q_agent.save(q_path)

    dqn_agent = DQNAgentWrapper(
        env=env, learning_starts=40, batch_size=32, seed=5, tensorboard_log=None
    )
    dqn_agent.train(total_timesteps=200, seed=5)
    dqn_path = tmp_path / "dqn.zip"
    dqn_agent.save(dqn_path)

    q_rec = generate_recommendation(
        student["id"],
        algorithm="q_learning",
        q_model_path=q_path,
        dqn_model_path=dqn_path,
        db_path=db,
    )
    dqn_rec = generate_recommendation(
        student["id"],
        algorithm="dqn",
        q_model_path=q_path,
        dqn_model_path=dqn_path,
        db_path=db,
    )
    assert q_rec["used_fallback"] is False
    assert dqn_rec["used_fallback"] is False
    assert q_rec["recommendation_id"] is not None
    assert dqn_rec["difficulty"] in ("Easy", "Medium", "Hard")
    assert len(dqn_rec["reason"]) > 20

    comp_recs = compare_agent_recommendations(
        student["id"], q_model_path=q_path, dqn_model_path=dqn_path, db_path=db
    )
    assert "q_learning" in comp_recs and "dqn" in comp_recs

    eval_out = compare_algorithms(
        q_agent=q_agent,
        dqn_agent=dqn_agent,
        seeds=(101, 202),
        episodes_per_profile=1,
        output_path=tmp_path / "comp.json",
    )
    assert set(eval_out["algorithms"].keys()) == {"random_baseline", "q_learning", "dqn"}


def test_student_observation_connects_quiz_performance(tmp_path: Path) -> None:
    db = tmp_path / "obs_connect.db"
    initialize_database(db)
    student = register_student("obs_u", "Obs User", "obs@example.com", "Pass1234", db_path=db)

    obs_before, ctx_before = build_student_observation(student["id"], db_path=db)
    assert obs_before.shape == (10,)
    assert ctx_before["attempt_count"] == 0

    qs = get_quiz_questions(student["id"], subject_id=1, topic_id=1, difficulty="Hard", count=2, db_path=db)
    submit_quiz_attempt(
        student["id"],
        1,
        1,
        "Hard",
        [{"question_id": q["id"], "selected_answer": q["correct_answer"]} for q in qs],
        20.0,
        db_path=db,
    )

    obs_after, ctx_after = build_student_observation(student["id"], db_path=db)
    assert ctx_after["attempt_count"] == 1
    assert obs_after[4] == 1.0  # recent accuracy 100%
    assert obs_after[7] == 1.0  # last difficulty Hard -> 1.0
    assert obs_after[0] >= obs_before[0]
