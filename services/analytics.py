"""Analytics queries for student-private dashboards and admin/developer views."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from data.database import get_connection, initialize_database


def get_student_dashboard_stats(
    student_id: int, db_path: str | Path | None = None
) -> dict[str, Any]:
    """Return high-level KPI stats strictly for a single student."""
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        attempts_row = conn.execute(
            """
            SELECT COUNT(*) AS total_quizzes,
                   COALESCE(AVG(score_pct), 0.0) AS avg_score,
                   COALESCE(SUM(total_questions), 0) AS total_questions,
                   COALESCE(SUM(correct_answers), 0) AS total_correct,
                   COALESCE(SUM(time_spent_seconds), 0.0) AS total_time_seconds
            FROM quiz_attempts
            WHERE student_id = ?
            """,
            (student_id,),
        ).fetchone()

        mastery_row = conn.execute(
            """
            SELECT COALESCE(AVG(mastery_score), 0.25) AS overall_mastery
            FROM student_progress
            WHERE student_id = ?
            """,
            (student_id,),
        ).fetchone()

        recs_count = conn.execute(
            "SELECT COUNT(*) AS cnt FROM recommendations WHERE student_id = ?",
            (student_id,),
        ).fetchone()

    return {
        "total_quizzes": int(attempts_row["total_quizzes"]),
        "avg_score": round(float(attempts_row["avg_score"]), 1),
        "total_questions": int(attempts_row["total_questions"]),
        "total_correct": int(attempts_row["total_correct"]),
        "total_time_seconds": round(float(attempts_row["total_time_seconds"]), 1),
        "overall_mastery": round(float(mastery_row["overall_mastery"]) * 100.0, 1),
        "recommendations_count": int(recs_count["cnt"]),
    }


def get_subject_mastery_summary(
    student_id: int, db_path: str | Path | None = None
) -> list[dict[str, Any]]:
    """Return average mastery and attempts per subject for one student."""
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT s.id AS subject_id,
                   s.name AS subject_name,
                   s.icon AS icon,
                   COALESCE(AVG(sp.mastery_score), 0.25) AS avg_mastery,
                   COALESCE(SUM(sp.attempts_count), 0) AS attempts_count,
                   COALESCE(SUM(sp.questions_answered), 0) AS questions_answered,
                   COALESCE(SUM(sp.questions_correct), 0) AS questions_correct
            FROM subjects s
            LEFT JOIN student_progress sp
                ON sp.subject_id = s.id AND sp.student_id = ?
            GROUP BY s.id, s.name, s.icon
            ORDER BY s.id
            """,
            (student_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_topic_performance(
    student_id: int, db_path: str | Path | None = None
) -> list[dict[str, Any]]:
    """Return topic-level mastery and accuracy for one student."""
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT t.id AS topic_id,
                   s.id AS subject_id,
                   s.name AS subject_name,
                   t.name AS topic_name,
                   COALESCE(sp.mastery_score, 0.25) AS mastery_score,
                   COALESCE(sp.attempts_count, 0) AS attempts_count,
                   COALESCE(sp.questions_answered, 0) AS questions_answered,
                   COALESCE(sp.questions_correct, 0) AS questions_correct,
                   COALESCE(sp.last_difficulty, 'Easy') AS last_difficulty,
                   COALESCE(sp.last_accuracy, 0.0) AS last_accuracy,
                   sp.updated_at
            FROM topics t
            JOIN subjects s ON s.id = t.subject_id
            LEFT JOIN student_progress sp
                ON sp.topic_id = t.id AND sp.student_id = ?
            ORDER BY s.id, t.id
            """,
            (student_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_recommendation_history(
    student_id: int, limit: int = 25, db_path: str | Path | None = None
) -> list[dict[str, Any]]:
    """Return stored AI recommendations strictly for one student."""
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT r.*, s.name AS subject_name, t.name AS topic_name
            FROM recommendations r
            JOIN subjects s ON s.id = r.recommended_subject_id
            LEFT JOIN topics t ON t.id = r.recommended_topic_id
            WHERE r.student_id = ?
            ORDER BY r.created_at DESC, r.id DESC
            LIMIT ?
            """,
            (student_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def get_admin_overview_stats(db_path: str | Path | None = None) -> dict[str, Any]:
    """Return aggregate platform statistics for developer/admin pages (no passwords)."""
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        counts = conn.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM students WHERE role = 'student') AS total_students,
                (SELECT COUNT(*) FROM subjects) AS total_subjects,
                (SELECT COUNT(*) FROM topics) AS total_topics,
                (SELECT COUNT(*) FROM questions) AS total_questions,
                (SELECT COUNT(*) FROM quiz_attempts) AS total_attempts,
                (SELECT COUNT(*) FROM recommendations) AS total_recommendations,
                (SELECT COUNT(*) FROM training_runs) AS total_training_runs,
                (SELECT COALESCE(AVG(score_pct), 0.0) FROM quiz_attempts) AS avg_quiz_score
            """
        ).fetchone()

        student_rows = conn.execute(
            """
            SELECT st.student_uid, st.username, st.full_name, st.preferred_difficulty,
                   st.created_at, st.last_login_at,
                   COUNT(qa.id) AS quizzes_taken,
                   COALESCE(AVG(qa.score_pct), 0.0) AS avg_score,
                   (SELECT COALESCE(AVG(sp.mastery_score), 0.25)
                    FROM student_progress sp WHERE sp.student_id = st.id) AS avg_mastery
            FROM students st
            LEFT JOIN quiz_attempts qa ON qa.student_id = st.id
            WHERE st.role = 'student'
            GROUP BY st.id
            ORDER BY st.created_at DESC
            """
        ).fetchall()

    return {
        "summary": dict(counts),
        "students": [dict(r) for r in student_rows],
    }


def get_question_bank_overview(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return question bank counts grouped by subject, topic, and difficulty."""
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT s.name AS subject_name,
                   t.name AS topic_name,
                   q.difficulty,
                   COUNT(*) AS question_count
            FROM questions q
            JOIN subjects s ON s.id = q.subject_id
            JOIN topics t ON t.id = q.topic_id
            GROUP BY s.name, t.name, q.difficulty
            ORDER BY s.id, t.id,
                     CASE q.difficulty
                         WHEN 'Easy' THEN 1
                         WHEN 'Medium' THEN 2
                         ELSE 3
                     END
            """
        ).fetchall()
        return [dict(r) for r in rows]


def get_all_questions_list(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return all questions with subject and topic metadata for admin inspection."""
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT q.id, s.name AS subject_name, t.name AS topic_name,
                   q.difficulty, q.question_text, q.correct_answer, q.explanation
            FROM questions q
            JOIN subjects s ON s.id = q.subject_id
            JOIN topics t ON t.id = q.topic_id
            ORDER BY s.id, t.id, q.id
            """
        ).fetchall()
        return [dict(r) for r in rows]


def get_training_runs(
    algorithm: str | None = None,
    limit: int = 30,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return recorded RL training runs from SQLite."""
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        if algorithm:
            rows = conn.execute(
                """
                SELECT * FROM training_runs
                WHERE algorithm = ?
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (algorithm, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM training_runs
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        runs = []
        for r in rows:
            item = dict(r)
            item["metrics"] = json.loads(item["metrics_json"])
            runs.append(item)
        return runs


def get_recommendation_distribution(
    student_id: int | None = None, db_path: str | Path | None = None
) -> list[dict[str, Any]]:
    """Return distribution of recommended (subject, difficulty, algorithm) pairs."""
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        if student_id is not None:
            rows = conn.execute(
                """
                SELECT s.name AS subject_name,
                       r.recommended_difficulty AS difficulty,
                       r.algorithm,
                       COUNT(*) AS count
                FROM recommendations r
                JOIN subjects s ON s.id = r.recommended_subject_id
                WHERE r.student_id = ?
                GROUP BY s.name, r.recommended_difficulty, r.algorithm
                ORDER BY count DESC
                """,
                (student_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT s.name AS subject_name,
                       r.recommended_difficulty AS difficulty,
                       r.algorithm,
                       COUNT(*) AS count
                FROM recommendations r
                JOIN subjects s ON s.id = r.recommended_subject_id
                GROUP BY s.name, r.recommended_difficulty, r.algorithm
                ORDER BY count DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]
