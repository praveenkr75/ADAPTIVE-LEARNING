"""Personalized RL recommendation engine bridging student SQLite state and RL agents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from agents.dqn_agent import DEFAULT_DQN_MODEL_PATH, DQNAgentWrapper
from agents.q_learning import DEFAULT_Q_MODEL_PATH, QLearningAgent
from data.database import get_connection, initialize_database, utc_now_iso
from environment.learning_env import DIFFICULTIES, SUBJECTS, action_to_pair, pair_to_action
from environment.reward import assess_difficulty_fit

DIFF_TO_NORM = {"Easy": 0.0, "Medium": 0.5, "Hard": 1.0, "Mixed": 0.5}
DIFF_TO_IDX = {"Easy": 0, "Medium": 1, "Hard": 2, "Mixed": 1}


def build_student_observation(
    student_id: int,
    db_path: str | Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Construct the 10-D RL observation vector from a student's real SQLite records."""
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        # 1. Subject masteries ordered according to environment.SUBJECTS
        subject_masteries: dict[str, float] = {}
        for subj_name in SUBJECTS:
            row = conn.execute(
                """
                SELECT AVG(sp.mastery_score) AS avg_mastery
                FROM student_progress sp
                JOIN subjects s ON s.id = sp.subject_id
                WHERE sp.student_id = ? AND s.name = ?
                """,
                (student_id, subj_name),
            ).fetchone()
            val = float(row["avg_mastery"]) if row and row["avg_mastery"] is not None else 0.25
            subject_masteries[subj_name] = float(np.clip(val, 0.0, 1.0))

        # 2. Recent quiz attempts for accuracy, difficulty history, and challenge balance
        attempts = conn.execute(
            """
            SELECT qa.score_pct, qa.difficulty, s.name AS subject_name
            FROM quiz_attempts qa
            JOIN subjects s ON s.id = qa.subject_id
            WHERE qa.student_id = ?
            ORDER BY qa.completed_at DESC, qa.id DESC
            LIMIT 10
            """,
            (student_id,),
        ).fetchall()

    if attempts:
        # Chronological order (oldest -> newest) so EMA & challenge balance mirror LearningEnv
        chron_attempts = list(reversed(attempts))
        accs = [float(a["score_pct"]) / 100.0 for a in chron_attempts]
        recent_accuracy = accs[-1]

        prev_performance = accs[0]
        for acc in accs[:-1]:
            prev_performance = 0.7 * prev_performance + 0.3 * acc

        diffs = [DIFF_TO_NORM.get(a["difficulty"], 0.5) for a in chron_attempts]
        avg_diff_history = float(np.mean(diffs[-5:]))
        last_diff_norm = diffs[-1]

        challenge_balance = 0.50
        for att in chron_attempts[-5:]:
            acc_i = float(att["score_pct"]) / 100.0
            diff_idx_i = DIFF_TO_IDX.get(att["difficulty"], 1)
            subj_m = subject_masteries.get(att["subject_name"], 0.25)
            too_easy, too_hard = assess_difficulty_fit(subj_m, diff_idx_i, acc_i)
            if too_easy:
                challenge_balance = max(0.0, challenge_balance - 0.15)
            elif too_hard:
                challenge_balance = min(1.0, challenge_balance + 0.15)
            else:
                challenge_balance = 0.5 * challenge_balance + 0.5 * 0.5
    else:
        mean_m = float(np.mean(list(subject_masteries.values())))
        recent_accuracy = float(np.clip(0.35 + 0.5 * mean_m, 0.1, 0.9))
        prev_performance = recent_accuracy
        avg_diff_history = 0.5
        last_diff_norm = 0.0 if mean_m < 0.35 else (0.5 if mean_m < 0.65 else 1.0)
        challenge_balance = 0.50

    mean_mastery = float(np.mean(list(subject_masteries.values())))
    learning_progress = float(np.clip((mean_mastery - 0.25) / 0.60, 0.0, 1.0))

    obs = np.array(
        [
            subject_masteries[SUBJECTS[0]],
            subject_masteries[SUBJECTS[1]],
            subject_masteries[SUBJECTS[2]],
            subject_masteries[SUBJECTS[3]],
            float(np.clip(recent_accuracy, 0.0, 1.0)),
            float(np.clip(prev_performance, 0.0, 1.0)),
            float(np.clip(avg_diff_history, 0.0, 1.0)),
            float(np.clip(last_diff_norm, 0.0, 1.0)),
            learning_progress,
            float(np.clip(challenge_balance, 0.0, 1.0)),
        ],
        dtype=np.float32,
    )

    context = {
        "subject_masteries": subject_masteries,
        "recent_accuracy": recent_accuracy,
        "prev_performance": prev_performance,
        "avg_diff_history": avg_diff_history,
        "learning_progress": learning_progress,
        "challenge_balance": challenge_balance,
        "attempt_count": len(attempts),
    }
    return obs, context


def _select_best_topic_for_subject(
    conn: Any,
    student_id: int,
    subject_name: str,
) -> dict[str, Any]:
    """Select the highest-priority topic within the RL-recommended subject."""
    row = conn.execute(
        """
        SELECT t.id AS topic_id, t.name AS topic_name, s.id AS subject_id,
               COALESCE(sp.mastery_score, 0.25) AS mastery_score,
               COALESCE(sp.attempts_count, 0) AS attempts_count
        FROM topics t
        JOIN subjects s ON s.id = t.subject_id
        LEFT JOIN student_progress sp
            ON sp.topic_id = t.id AND sp.student_id = ?
        WHERE s.name = ?
        ORDER BY mastery_score ASC, attempts_count ASC, t.id ASC
        LIMIT 1
        """,
        (student_id, subject_name),
    ).fetchone()
    if not row:
        raise ValueError(f"No topics found for subject '{subject_name}'")
    return dict(row)


def _format_reason(
    algorithm_label: str,
    subject_name: str,
    topic_name: str,
    difficulty: str,
    context: dict[str, Any],
    topic_mastery: float,
    max_q: float | None,
) -> str:
    """Create a transparent, data-grounded explanation for the recommendation."""
    subj_mastery = context["subject_masteries"].get(subject_name, 0.25)
    recent_acc_pct = context["recent_accuracy"] * 100.0
    q_part = f" (policy Q-value={max_q:.2f})" if max_q is not None else ""

    if subj_mastery < 0.40:
        mastery_note = (
            f"Your current {subject_name} mastery is {subj_mastery:.0%}, and '{topic_name}' "
            f"is your lowest-mastery topic ({topic_mastery:.0%})."
        )
    elif subj_mastery < 0.70:
        mastery_note = (
            f"You have developing mastery ({subj_mastery:.0%}) in {subject_name}; practicing "
            f"'{topic_name}' ({topic_mastery:.0%}) keeps you in your optimal challenge zone."
        )
    else:
        mastery_note = (
            f"With {subj_mastery:.0%} mastery in {subject_name}, {difficulty} questions on "
            f"'{topic_name}' challenge your advanced retention."
        )

    return (
        f"{algorithm_label} selected {subject_name} ({difficulty}){q_part} based on your "
        f"recent quiz accuracy of {recent_acc_pct:.0f}%. {mastery_note}"
    )


def _heuristic_fallback_action(context: dict[str, Any]) -> tuple[int, str]:
    """Zone-of-Proximal-Development heuristic used only if no trained RL model exists yet."""
    masteries = context["subject_masteries"]
    weakest_subj = min(SUBJECTS, key=lambda s: masteries.get(s, 0.25))
    subj_idx = SUBJECTS.index(weakest_subj)
    m = masteries.get(weakest_subj, 0.25)
    diff_idx = 0 if m < 0.40 else (1 if m < 0.70 else 2)
    return pair_to_action(subj_idx, diff_idx), "ZPD Heuristic Fallback (untrained model)"


def generate_recommendation(
    student_id: int,
    algorithm: str = "dqn",
    quiz_attempt_id: int | None = None,
    save_to_db: bool = True,
    q_model_path: str | Path = DEFAULT_Q_MODEL_PATH,
    dqn_model_path: str | Path = DEFAULT_DQN_MODEL_PATH,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Recommend the next subject, topic, and difficulty using Q-Learning or DQN."""
    initialize_database(db_path)
    obs, context = build_student_observation(student_id, db_path=db_path)

    used_fallback = False
    algo_label = algorithm.upper()
    max_q: float | None = None
    q_values: list[float] = []

    if algorithm == "q_learning":
        algo_label = "Q-Learning"
        if Path(q_model_path).exists():
            agent = QLearningAgent.load(q_model_path)
            action, meta = agent.predict(obs, deterministic=True)
            max_q = meta.get("max_q")
            q_values = meta.get("q_values", [])
        else:
            action, algo_label = _heuristic_fallback_action(context)
            used_fallback = True
    elif algorithm == "dqn":
        algo_label = "DQN (Deep Q-Network)"
        if Path(dqn_model_path).exists():
            agent = DQNAgentWrapper.load(dqn_model_path)
            action, meta = agent.predict(obs, deterministic=True)
            max_q = meta.get("max_q")
            q_values = meta.get("q_values", [])
        else:
            action, algo_label = _heuristic_fallback_action(context)
            used_fallback = True
    else:
        raise ValueError(f"Unsupported algorithm '{algorithm}'. Choose 'q_learning' or 'dqn'.")

    subj_idx, diff_idx = action_to_pair(action)
    rec_subject = SUBJECTS[subj_idx]
    rec_difficulty = DIFFICULTIES[diff_idx]

    with get_connection(db_path) as conn:
        topic_info = _select_best_topic_for_subject(conn, student_id, rec_subject)
        reason = _format_reason(
            algorithm_label=algo_label,
            subject_name=rec_subject,
            topic_name=topic_info["topic_name"],
            difficulty=rec_difficulty,
            context=context,
            topic_mastery=float(topic_info["mastery_score"]),
            max_q=max_q,
        )

        created_at = utc_now_iso()
        rec_id: int | None = None
        if save_to_db:
            cursor = conn.execute(
                """
                INSERT INTO recommendations (
                    student_id, quiz_attempt_id, algorithm, action_id,
                    recommended_subject_id, recommended_topic_id,
                    recommended_difficulty, confidence_score, reason,
                    state_snapshot_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    student_id,
                    quiz_attempt_id,
                    algorithm if not used_fallback else f"{algorithm}_fallback",
                    int(action),
                    int(topic_info["subject_id"]),
                    int(topic_info["topic_id"]),
                    rec_difficulty,
                    max_q,
                    reason,
                    json.dumps({"obs": obs.tolist(), "context": context}),
                    created_at,
                ),
            )
            rec_id = int(cursor.lastrowid)

    return {
        "recommendation_id": rec_id,
        "student_id": student_id,
        "algorithm": algorithm,
        "algorithm_label": algo_label,
        "used_fallback": used_fallback,
        "action_id": int(action),
        "subject_id": int(topic_info["subject_id"]),
        "subject_name": rec_subject,
        "topic_id": int(topic_info["topic_id"]),
        "topic_name": topic_info["topic_name"],
        "topic_mastery": float(topic_info["mastery_score"]),
        "difficulty": rec_difficulty,
        "confidence_score": max_q,
        "q_values": q_values,
        "reason": reason,
        "observation": obs.tolist(),
        "context": context,
        "created_at": created_at,
    }


def compare_agent_recommendations(
    student_id: int,
    q_model_path: str | Path = DEFAULT_Q_MODEL_PATH,
    dqn_model_path: str | Path = DEFAULT_DQN_MODEL_PATH,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compare Q-Learning and DQN recommendations side-by-side without mutating history."""
    q_rec = generate_recommendation(
        student_id=student_id,
        algorithm="q_learning",
        save_to_db=False,
        q_model_path=q_model_path,
        dqn_model_path=dqn_model_path,
        db_path=db_path,
    )
    dqn_rec = generate_recommendation(
        student_id=student_id,
        algorithm="dqn",
        save_to_db=False,
        q_model_path=q_model_path,
        dqn_model_path=dqn_model_path,
        db_path=db_path,
    )
    return {
        "q_learning": q_rec,
        "dqn": dqn_rec,
        "same_action": q_rec["action_id"] == dqn_rec["action_id"],
        "same_subject": q_rec["subject_name"] == dqn_rec["subject_name"],
        "same_difficulty": q_rec["difficulty"] == dqn_rec["difficulty"],
    }
