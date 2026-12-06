"""Tests for multi-student authentication, hashing, isolation, and persistence."""

from pathlib import Path

import pytest

from data.database import get_connection, initialize_database
from services.analytics import get_student_dashboard_stats
from services.authentication import (
    AuthError,
    authenticate_student,
    change_password,
    get_student_profile,
    has_admin_account,
    register_admin_account,
    register_student,
    update_student_profile,
)
from services.quiz_service import get_quiz_questions, get_student_quiz_history, submit_quiz_attempt


def test_student_registration_and_password_hashing(tmp_path: Path) -> None:
    db = tmp_path / "test_auth.db"
    initialize_database(db)

    student = register_student(
        username="alice_dev",
        full_name="Alice Johnson",
        email="alice@example.com",
        password="SecurePassword123!",
        learning_goal="Learn RL",
        db_path=db,
    )
    assert student["student_uid"].startswith("STU-")
    assert student["username"] == "alice_dev"
    assert "password_hash" not in student

    # Verify password is never stored as plain text in SQLite
    with get_connection(db) as conn:
        row = conn.execute(
            "SELECT password_hash FROM students WHERE id = ?", (student["id"],)
        ).fetchone()
    assert row is not None
    assert "SecurePassword123!" not in row["password_hash"]
    assert row["password_hash"].startswith("pbkdf2_sha256$")


def test_login_and_password_verification(tmp_path: Path) -> None:
    db = tmp_path / "test_login.db"
    register_student("bob_ml", "Bob Smith", "bob@example.com", "MyPass999", db_path=db)

    # Login by username and by email
    by_user = authenticate_student("bob_ml", "MyPass999", db_path=db)
    by_email = authenticate_student("BOB@EXAMPLE.COM", "MyPass999", db_path=db)
    assert by_user["id"] == by_email["id"]
    assert by_user["last_login_at"] is not None

    with pytest.raises(AuthError):
        authenticate_student("bob_ml", "WrongPassword", db_path=db)


def test_duplicate_accounts_rejected(tmp_path: Path) -> None:
    db = tmp_path / "test_dup.db"
    register_student("carol", "Carol Lee", "carol@example.com", "Pass1234", db_path=db)

    with pytest.raises(AuthError, match="already exists"):
        register_student("carol", "Carol Two", "carol2@example.com", "Pass1234", db_path=db)

    with pytest.raises(AuthError, match="already exists"):
        register_student("carol2", "Carol Two", "CAROL@example.com", "Pass1234", db_path=db)


def test_student_data_separation_and_persistence(tmp_path: Path) -> None:
    db = tmp_path / "test_iso.db"
    s1 = register_student("stu_one", "Student One", "s1@example.com", "Pass1111", db_path=db)
    s2 = register_student("stu_two", "Student Two", "s2@example.com", "Pass2222", db_path=db)

    # Cross-student private profile access must be blocked
    with pytest.raises(AuthError, match="Access denied"):
        get_student_profile(s1["id"], requesting_student_id=s2["id"], db_path=db)

    # Submit a quiz only for s1
    qs = get_quiz_questions(s1["id"], subject_id=1, topic_id=1, count=2, db_path=db)
    answers = [{"question_id": q["id"], "selected_answer": q["correct_answer"]} for q in qs]
    submit_quiz_attempt(s1["id"], 1, 1, "Easy", answers, 15.0, db_path=db)

    # s1 sees 1 quiz; s2 sees 0 quizzes
    assert len(get_student_quiz_history(s1["id"], db_path=db)) == 1
    assert len(get_student_quiz_history(s2["id"], db_path=db)) == 0
    assert get_student_dashboard_stats(s1["id"], db_path=db)["total_quizzes"] == 1
    assert get_student_dashboard_stats(s2["id"], db_path=db)["total_quizzes"] == 0

    # Re-initialize database (simulating restart) and verify persistence
    initialize_database(db)
    reloaded = authenticate_student("stu_one", "Pass1111", db_path=db)
    assert reloaded["student_uid"] == s1["student_uid"]
    assert len(get_student_quiz_history(reloaded["id"], db_path=db)) == 1


def test_profile_update_and_password_change(tmp_path: Path) -> None:
    db = tmp_path / "test_profile.db"
    s = register_student("dan", "Dan Brown", "dan@example.com", "OldPass12", db_path=db)

    updated = update_student_profile(s["id"], "Daniel Brown", "Master CS", "Hard", db_path=db)
    assert updated["full_name"] == "Daniel Brown"
    assert updated["preferred_difficulty"] == "Hard"

    change_password(s["id"], "OldPass12", "NewPass34", db_path=db)
    with pytest.raises(AuthError):
        authenticate_student("dan", "OldPass12", db_path=db)
    assert authenticate_student("dan", "NewPass34", db_path=db)["id"] == s["id"]


def test_admin_registration_protection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "test_admin_sec.db"
    monkeypatch.delenv("ADAPTIVELEARN_ADMIN_KEY", raising=False)
    assert has_admin_account(db_path=db) is False

    # First admin bootstrap succeeds when none exists
    adm1 = register_admin_account("adm1", "Admin One", "adm1@example.com", "AdminPass1", db_path=db)
    assert adm1["role"] == "admin"
    assert has_admin_account(db_path=db) is True

    # Second admin without ADAPTIVELEARN_ADMIN_KEY is blocked
    with pytest.raises(AuthError, match="already exists"):
        register_admin_account("adm2", "Admin Two", "adm2@example.com", "AdminPass2", db_path=db)

    # With ADAPTIVELEARN_ADMIN_KEY set, wrong key fails and right key succeeds
    monkeypatch.setenv("ADAPTIVELEARN_ADMIN_KEY", "SecretSetupKey99")
    with pytest.raises(AuthError, match="Invalid Developer/Admin setup key"):
        register_admin_account(
            "adm2", "Admin Two", "adm2@example.com", "AdminPass2", setup_key="wrong", db_path=db
        )
    adm2 = register_admin_account(
        "adm2",
        "Admin Two",
        "adm2@example.com",
        "AdminPass2",
        setup_key="SecretSetupKey99",
        db_path=db,
    )
    assert adm2["role"] == "admin"
