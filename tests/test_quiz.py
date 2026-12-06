"""Tests for question bank seeding, selection, quiz scoring, and independence from RL."""

from pathlib import Path

import pytest

from data.database import add_question, get_connection, initialize_database, list_subjects, list_topics
from services.authentication import register_student
from services.quiz_service import get_quiz_questions, get_student_quiz_history, submit_quiz_attempt


def test_question_bank_seeding_and_extension(tmp_path: Path) -> None:
    db = tmp_path / "quiz_bank.db"
    initialize_database(db)

    subjects = list_subjects(db_path=db)
    assert len(subjects) == 4
    topics = list_topics(db_path=db)
    assert len(topics) >= 16

    with get_connection(db) as conn:
        counts = conn.execute(
            """
            SELECT s.name, COUNT(q.id) AS cnt
            FROM subjects s
            JOIN questions q ON q.subject_id = s.id
            GROUP BY s.id
            """
        ).fetchall()
    assert all(row["cnt"] >= 10 for row in counts)

    new_id = add_question(
        subject_name="Python Programming",
        topic_name="Data Structures",
        difficulty="Easy",
        question_text="Which method adds a single element to the end of a Python list?",
        options=["append()", "extend()", "insert()", "push()"],
        correct_answer="append()",
        explanation="`list.append(x)` appends a single item to the end of the list.",
        db_path=db,
    )
    assert new_id > 0


def test_quiz_scoring_avoids_repetition_and_persists(tmp_path: Path) -> None:
    db = tmp_path / "quiz_flow.db"
    initialize_database(db)
    student = register_student("quizzer", "Quiz Student", "quiz@example.com", "Pass1234", db_path=db)

    # Works independently without any RL models
    qs1 = get_quiz_questions(
        student_id=student["id"],
        subject_id=1,
        topic_id=1,
        difficulty="Mixed",
        count=2,
        seed=42,
        db_path=db,
    )
    assert len(qs1) == 2

    # Answer 1 right and 1 wrong
    submitted = [
        {"question_id": qs1[0]["id"], "selected_answer": qs1[0]["correct_answer"]},
        {
            "question_id": qs1[1]["id"],
            "selected_answer": next(o for o in qs1[1]["options"] if o != qs1[1]["correct_answer"]),
        },
    ]
    res = submit_quiz_attempt(
        student_id=student["id"],
        subject_id=1,
        topic_id=1,
        difficulty="Mixed",
        submitted_answers=submitted,
        time_spent_seconds=34.5,
        db_path=db,
    )
    assert res["correct_answers"] == 1
    assert res["total_questions"] == 2
    assert res["score_pct"] == 50.0
    assert res["feedback"][0]["is_correct"] is True
    assert res["feedback"][1]["is_correct"] is False
    assert len(res["feedback"][1]["explanation"]) > 0

    # Next quiz selection on same topic should prioritize unseen questions!
    qs2 = get_quiz_questions(
        student_id=student["id"],
        subject_id=1,
        topic_id=1,
        difficulty="Mixed",
        count=2,
        seed=42,
        db_path=db,
    )
    ids1 = {q["id"] for q in qs1}
    ids2 = {q["id"] for q in qs2}
    assert ids1.isdisjoint(ids2)

    history = get_student_quiz_history(student["id"], db_path=db)
    assert len(history) == 1
    assert history[0]["time_spent_seconds"] == 34.5


def test_quiz_submission_rejects_duplicates_and_wrong_topic(tmp_path: Path) -> None:
    db = tmp_path / "quiz_guard.db"
    initialize_database(db)
    student = register_student("guard_u", "Guard User", "guard@example.com", "Pass1234", db_path=db)
    qs = get_quiz_questions(student["id"], subject_id=1, topic_id=1, count=2, db_path=db)

    # Duplicate question IDs rejected
    with pytest.raises(ValueError, match="Duplicate question IDs"):
        submit_quiz_attempt(
            student["id"],
            1,
            1,
            "Easy",
            [
                {"question_id": qs[0]["id"], "selected_answer": qs[0]["correct_answer"]},
                {"question_id": qs[0]["id"], "selected_answer": qs[0]["correct_answer"]},
            ],
            10.0,
            db_path=db,
        )

    # Question belonging to topic 1 submitted against topic 2 rejected
    with pytest.raises(ValueError, match="does not match"):
        submit_quiz_attempt(
            student["id"],
            1,
            2,
            "Easy",
            [{"question_id": qs[0]["id"], "selected_answer": qs[0]["correct_answer"]}],
            10.0,
            db_path=db,
        )
