"""Interactive quiz selection, scoring, mastery tracking, and SQLite persistence."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from data.database import get_connection, initialize_database, utc_now_iso
from environment.reward import assess_difficulty_fit


def _get_recently_seen_question_ids(
    conn: Any, student_id: int, topic_id: int, limit_attempts: int = 5
) -> set[int]:
    """Collect question IDs seen in the student's most recent attempts for a topic."""
    rows = conn.execute(
        """
        SELECT answers_json
        FROM quiz_attempts
        WHERE student_id = ? AND topic_id = ?
        ORDER BY completed_at DESC, id DESC
        LIMIT ?
        """,
        (student_id, topic_id, limit_attempts),
    ).fetchall()

    seen: set[int] = set()
    for row in rows:
        try:
            answers = json.loads(row["answers_json"])
            for item in answers:
                if "question_id" in item:
                    seen.add(int(item["question_id"]))
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
    return seen


def get_quiz_questions(
    student_id: int,
    subject_id: int,
    topic_id: int,
    difficulty: str = "All",
    count: int = 4,
    seed: int | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Select quiz questions for a topic, prioritizing unseen questions to avoid repetition."""
    initialize_database(db_path)
    if count <= 0:
        raise ValueError("Question count must be positive.")

    rng = random.Random(seed)
    with get_connection(db_path) as conn:
        if difficulty in ("Easy", "Medium", "Hard"):
            primary_rows = conn.execute(
                """
                SELECT q.*, s.name AS subject_name, t.name AS topic_name
                FROM questions q
                JOIN subjects s ON s.id = q.subject_id
                JOIN topics t ON t.id = q.topic_id
                WHERE q.subject_id = ? AND q.topic_id = ? AND q.difficulty = ?
                ORDER BY q.id
                """,
                (subject_id, topic_id, difficulty),
            ).fetchall()
            fallback_rows = conn.execute(
                """
                SELECT q.*, s.name AS subject_name, t.name AS topic_name
                FROM questions q
                JOIN subjects s ON s.id = q.subject_id
                JOIN topics t ON t.id = q.topic_id
                WHERE q.subject_id = ? AND q.topic_id = ? AND q.difficulty != ?
                ORDER BY q.id
                """,
                (subject_id, topic_id, difficulty),
            ).fetchall()
        else:
            primary_rows = conn.execute(
                """
                SELECT q.*, s.name AS subject_name, t.name AS topic_name
                FROM questions q
                JOIN subjects s ON s.id = q.subject_id
                JOIN topics t ON t.id = q.topic_id
                WHERE q.subject_id = ? AND q.topic_id = ?
                ORDER BY q.id
                """,
                (subject_id, topic_id),
            ).fetchall()
            fallback_rows = []

        seen_ids = _get_recently_seen_question_ids(conn, student_id, topic_id)

    def _split_unseen_seen(rows: list[Any]) -> list[dict[str, Any]]:
        unseen = [dict(r) for r in rows if int(r["id"]) not in seen_ids]
        seen = [dict(r) for r in rows if int(r["id"]) in seen_ids]
        rng.shuffle(unseen)
        rng.shuffle(seen)
        return unseen + seen

    ordered = _split_unseen_seen(primary_rows)
    if len(ordered) < count and fallback_rows:
        ordered.extend(_split_unseen_seen(fallback_rows))

    selected = ordered[:count]
    for q in selected:
        q["options"] = json.loads(q["options_json"])
    return selected


def _compute_updated_mastery(
    mastery_before: float,
    accuracy: float,
    difficulty: str,
) -> float:
    """Update topic mastery based on quiz accuracy and difficulty appropriateness."""
    diff_map = {"Easy": 0, "Medium": 1, "Hard": 2, "Mixed": 1}
    diff_idx = diff_map.get(difficulty, 1)
    too_easy, too_hard = assess_difficulty_fit(mastery_before, diff_idx, accuracy)

    if too_easy:
        delta = 0.015 * accuracy
    elif too_hard:
        delta = 0.03 * accuracy - 0.015
    else:
        diff_mult = 0.85 + 0.30 * diff_idx
        delta = diff_mult * (0.04 + 0.10 * accuracy) - (0.02 if accuracy < 0.4 else 0.0)

    return float(min(1.0, max(0.05, mastery_before + delta)))


def submit_quiz_attempt(
    student_id: int,
    subject_id: int,
    topic_id: int,
    difficulty: str,
    submitted_answers: list[dict[str, Any]],
    time_spent_seconds: float,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Grade a submitted quiz, persist attempt to SQLite, and update student topic mastery."""
    initialize_database(db_path)
    if not submitted_answers:
        raise ValueError("Cannot submit an empty quiz.")
    if difficulty not in ("Easy", "Medium", "Hard", "Mixed"):
        raise ValueError(f"Invalid difficulty label: {difficulty}")

    q_ids = [int(item["question_id"]) for item in submitted_answers]
    if len(q_ids) != len(set(q_ids)):
        raise ValueError("Duplicate question IDs in submitted answers are not allowed.")
    placeholders = ",".join("?" for _ in q_ids)

    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM questions WHERE id IN ({placeholders})",
            tuple(q_ids),
        ).fetchall()
        q_lookup = {int(r["id"]): dict(r) for r in rows}

        if len(q_lookup) != len(q_ids):
            raise ValueError("One or more submitted question IDs do not exist.")
        for q in q_lookup.values():
            if int(q["subject_id"]) != int(subject_id) or int(q["topic_id"]) != int(topic_id):
                raise ValueError("Submitted question does not match the selected subject or topic.")

        feedback: list[dict[str, Any]] = []
        correct_count = 0

        for item in submitted_answers:
            qid = int(item["question_id"])
            selected = str(item.get("selected_answer", ""))
            q = q_lookup[qid]
            is_correct = selected == q["correct_answer"]
            if is_correct:
                correct_count += 1
            feedback.append(
                {
                    "question_id": qid,
                    "question_text": q["question_text"],
                    "difficulty": q["difficulty"],
                    "selected_answer": selected,
                    "correct_answer": q["correct_answer"],
                    "is_correct": is_correct,
                    "explanation": q["explanation"],
                }
            )

        total_questions = len(submitted_answers)
        accuracy = correct_count / total_questions
        score_pct = round(accuracy * 100.0, 2)
        now = utc_now_iso()

        cursor = conn.execute(
            """
            INSERT INTO quiz_attempts (
                student_id, subject_id, topic_id, difficulty,
                total_questions, correct_answers, score_pct,
                time_spent_seconds, answers_json, completed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                subject_id,
                topic_id,
                difficulty,
                total_questions,
                correct_count,
                score_pct,
                max(0.0, float(time_spent_seconds)),
                json.dumps(feedback),
                now,
            ),
        )
        attempt_id = int(cursor.lastrowid)

        prog_row = conn.execute(
            """
            SELECT * FROM student_progress
            WHERE student_id = ? AND topic_id = ?
            """,
            (student_id, topic_id),
        ).fetchone()

        if prog_row:
            mastery_before = float(prog_row["mastery_score"])
            mastery_after = _compute_updated_mastery(mastery_before, accuracy, difficulty)
            conn.execute(
                """
                UPDATE student_progress
                SET mastery_score = ?,
                    attempts_count = attempts_count + 1,
                    questions_answered = questions_answered + ?,
                    questions_correct = questions_correct + ?,
                    last_difficulty = ?,
                    last_accuracy = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    mastery_after,
                    total_questions,
                    correct_count,
                    difficulty,
                    accuracy,
                    now,
                    int(prog_row["id"]),
                ),
            )
        else:
            mastery_before = 0.25
            mastery_after = _compute_updated_mastery(mastery_before, accuracy, difficulty)
            conn.execute(
                """
                INSERT INTO student_progress (
                    student_id, subject_id, topic_id, mastery_score,
                    attempts_count, questions_answered, questions_correct,
                    last_difficulty, last_accuracy, updated_at
                )
                VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?, ?)
                """,
                (
                    student_id,
                    subject_id,
                    topic_id,
                    mastery_after,
                    total_questions,
                    correct_count,
                    difficulty,
                    accuracy,
                    now,
                ),
            )

        subj_row = conn.execute(
            "SELECT name FROM subjects WHERE id = ?", (subject_id,)
        ).fetchone()
        topic_row = conn.execute(
            "SELECT name FROM topics WHERE id = ?", (topic_id,)
        ).fetchone()

        return {
            "attempt_id": attempt_id,
            "student_id": student_id,
            "subject_id": subject_id,
            "subject_name": subj_row["name"] if subj_row else "",
            "topic_id": topic_id,
            "topic_name": topic_row["name"] if topic_row else "",
            "difficulty": difficulty,
            "total_questions": total_questions,
            "correct_answers": correct_count,
            "score_pct": score_pct,
            "accuracy": accuracy,
            "time_spent_seconds": float(time_spent_seconds),
            "mastery_before": mastery_before,
            "mastery_after": mastery_after,
            "mastery_delta": mastery_after - mastery_before,
            "completed_at": now,
            "feedback": feedback,
        }


def get_student_quiz_history(
    student_id: int,
    limit: int = 50,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return quiz attempt history strictly scoped to the given student_id."""
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT qa.*, s.name AS subject_name, t.name AS topic_name
            FROM quiz_attempts qa
            JOIN subjects s ON s.id = qa.subject_id
            JOIN topics t ON t.id = qa.topic_id
            WHERE qa.student_id = ?
            ORDER BY qa.completed_at DESC, qa.id DESC
            LIMIT ?
            """,
            (student_id, limit),
        ).fetchall()
        results = []
        for r in rows:
            item = dict(r)
            item["feedback"] = json.loads(item["answers_json"])
            results.append(item)
        return results
