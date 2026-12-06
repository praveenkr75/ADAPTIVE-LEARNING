"""Multi-student authentication, password hashing, and profile management."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from data.database import get_connection, initialize_database, utc_now_iso

PBKDF2_ITERATIONS = 200_000
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AuthError(ValueError):
    """Raised on authentication, registration, or authorization validation failures."""


def hash_password(password: str) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    if not password or len(password) < 6:
        raise AuthError("Password must be at least 6 characters long.")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2-HMAC-SHA256 hash."""
    try:
        scheme, iter_str, salt_hex, hash_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except (ValueError, TypeError):
        return False

    candidate = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(candidate, expected)


def _sanitize_student_row(row: sqlite3.Row) -> dict[str, Any]:
    """Return a student dictionary excluding sensitive fields like password_hash."""
    return {
        "id": int(row["id"]),
        "student_uid": row["student_uid"],
        "username": row["username"],
        "full_name": row["full_name"],
        "email": row["email"],
        "role": row["role"],
        "learning_goal": row["learning_goal"],
        "preferred_difficulty": row["preferred_difficulty"],
        "created_at": row["created_at"],
        "last_login_at": row["last_login_at"],
    }


def _initialize_student_progress(conn: sqlite3.Connection, student_id: int) -> None:
    """Create isolated baseline progress rows for all topics for a new student."""
    now = utc_now_iso()
    conn.execute(
        """
        INSERT OR IGNORE INTO student_progress (
            student_id, subject_id, topic_id, mastery_score,
            attempts_count, questions_answered, questions_correct,
            last_difficulty, last_accuracy, updated_at
        )
        SELECT ?, subject_id, id, 0.25, 0, 0, 0, 'Easy', 0.0, ?
        FROM topics
        """,
        (student_id, now),
    )


def register_student(
    username: str,
    full_name: str,
    email: str,
    password: str,
    learning_goal: str = "",
    preferred_difficulty: str = "Medium",
    role: str = "student",
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Register a new student account with unique student_uid and hashed password."""
    initialize_database(db_path)

    clean_username = username.strip()
    clean_name = full_name.strip()
    clean_email = email.strip().lower()
    clean_goal = learning_goal.strip()

    if not USERNAME_RE.match(clean_username):
        raise AuthError(
            "Username must be 3-32 characters and contain only letters, digits, '.', '_', or '-'."
        )
    if not clean_name:
        raise AuthError("Full name is required.")
    if not EMAIL_RE.match(clean_email):
        raise AuthError("Please provide a valid email address.")
    if preferred_difficulty not in ("Easy", "Medium", "Hard"):
        raise AuthError("Preferred difficulty must be Easy, Medium, or Hard.")
    if role not in ("student", "admin"):
        raise AuthError("Invalid role.")

    pw_hash = hash_password(password)
    student_uid = f"STU-{uuid.uuid4().hex[:10].upper()}"
    now = utc_now_iso()

    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT id FROM students WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?)",
            (clean_username, clean_email),
        ).fetchone()
        if existing:
            raise AuthError("An account with this username or email already exists.")

        cursor = conn.execute(
            """
            INSERT INTO students (
                student_uid, username, full_name, email, password_hash,
                role, learning_goal, preferred_difficulty, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_uid,
                clean_username,
                clean_name,
                clean_email,
                pw_hash,
                role,
                clean_goal,
                preferred_difficulty,
                now,
            ),
        )
        student_id = int(cursor.lastrowid)
        _initialize_student_progress(conn, student_id)
        row = conn.execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
        return _sanitize_student_row(row)


def has_admin_account(db_path: str | Path | None = None) -> bool:
    """Return True if at least one developer/admin account exists."""
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT 1 FROM students WHERE role = 'admin' LIMIT 1").fetchone()
        return row is not None


def register_admin_account(
    username: str,
    full_name: str,
    email: str,
    password: str,
    setup_key: str = "",
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Register a developer/admin account with bootstrap-once or setup-key enforcement.

    If `ADAPTIVELEARN_ADMIN_KEY` is configured in the environment, `setup_key` must match it.
    Otherwise, only the initial admin account may be bootstrapped when none exists yet;
    subsequent admin creation requires `ADAPTIVELEARN_ADMIN_KEY` to prevent student self-promotion.
    """
    configured_key = os.environ.get("ADAPTIVELEARN_ADMIN_KEY", "")
    if configured_key:
        if not setup_key or not hmac.compare_digest(setup_key, configured_key):
            raise AuthError("Invalid Developer/Admin setup key.")
    elif has_admin_account(db_path=db_path):
        raise AuthError(
            "An admin account already exists. Set ADAPTIVELEARN_ADMIN_KEY to register additional admins."
        )

    return register_student(
        username=username,
        full_name=full_name,
        email=email,
        password=password,
        learning_goal="RL Research & Platform Administration",
        preferred_difficulty="Hard",
        role="admin",
        db_path=db_path,
    )


def authenticate_student(
    username_or_email: str,
    password: str,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Authenticate a student by username or email and verify password hash."""
    initialize_database(db_path)
    identifier = username_or_email.strip()
    if not identifier or not password:
        raise AuthError("Username/email and password are required.")

    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT * FROM students
            WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?)
            """,
            (identifier, identifier),
        ).fetchone()
        if not row or not verify_password(password, row["password_hash"]):
            raise AuthError("Invalid username/email or password.")

        now = utc_now_iso()
        conn.execute(
            "UPDATE students SET last_login_at = ? WHERE id = ?",
            (now, int(row["id"])),
        )
        _initialize_student_progress(conn, int(row["id"]))
        updated = conn.execute("SELECT * FROM students WHERE id = ?", (int(row["id"]),)).fetchone()
        return _sanitize_student_row(updated)


def get_student_profile(
    student_id: int,
    requesting_student_id: int | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Retrieve a student's own sanitized profile, enforcing per-student isolation."""
    if requesting_student_id is not None and requesting_student_id != student_id:
        raise AuthError("Access denied: cannot view another student's private profile.")

    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
        if not row:
            raise AuthError("Student account not found.")
        return _sanitize_student_row(row)


def update_student_profile(
    student_id: int,
    full_name: str,
    learning_goal: str,
    preferred_difficulty: str,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Update profile settings for the logged-in student."""
    clean_name = full_name.strip()
    if not clean_name:
        raise AuthError("Full name cannot be empty.")
    if preferred_difficulty not in ("Easy", "Medium", "Hard"):
        raise AuthError("Preferred difficulty must be Easy, Medium, or Hard.")

    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE students
            SET full_name = ?, learning_goal = ?, preferred_difficulty = ?
            WHERE id = ?
            """,
            (clean_name, learning_goal.strip(), preferred_difficulty, student_id),
        )
        row = conn.execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
        if not row:
            raise AuthError("Student account not found.")
        return _sanitize_student_row(row)


def change_password(
    student_id: int,
    current_password: str,
    new_password: str,
    db_path: str | Path | None = None,
) -> None:
    """Change password after verifying the student's current password."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT password_hash FROM students WHERE id = ?", (student_id,)
        ).fetchone()
        if not row:
            raise AuthError("Student account not found.")
        if not verify_password(current_password, row["password_hash"]):
            raise AuthError("Current password is incorrect.")
        new_hash = hash_password(new_password)
        conn.execute(
            "UPDATE students SET password_hash = ? WHERE id = ?",
            (new_hash, student_id),
        )
