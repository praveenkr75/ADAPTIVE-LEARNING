"""SQLite database schema, initialization, and seeding for AdaptiveLearn AI."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "adaptivelearn.db"
DEFAULT_QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the SQLite database path from argument, env var, or default."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.environ.get("ADAPTIVELEARN_DB_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_DB_PATH


@contextmanager
def get_connection(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a transactional SQLite connection with foreign keys enabled."""
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_uid TEXT UNIQUE NOT NULL,
    username TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'student' CHECK(role IN ('student', 'admin')),
    learning_goal TEXT NOT NULL DEFAULT '',
    preferred_difficulty TEXT NOT NULL DEFAULT 'Medium' CHECK(preferred_difficulty IN ('Easy', 'Medium', 'Hard')),
    created_at TEXT NOT NULL,
    last_login_at TEXT
);

CREATE TABLE IF NOT EXISTS subjects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    icon TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS topics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE,
    UNIQUE(subject_id, name)
);

CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER NOT NULL,
    topic_id INTEGER NOT NULL,
    difficulty TEXT NOT NULL CHECK(difficulty IN ('Easy', 'Medium', 'Hard')),
    question_text TEXT NOT NULL,
    options_json TEXT NOT NULL,
    correct_answer TEXT NOT NULL,
    explanation TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE,
    FOREIGN KEY (topic_id) REFERENCES topics(id) ON DELETE CASCADE,
    UNIQUE(subject_id, topic_id, question_text)
);

CREATE TABLE IF NOT EXISTS quiz_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    subject_id INTEGER NOT NULL,
    topic_id INTEGER NOT NULL,
    difficulty TEXT NOT NULL CHECK(difficulty IN ('Easy', 'Medium', 'Hard', 'Mixed')),
    total_questions INTEGER NOT NULL CHECK(total_questions > 0),
    correct_answers INTEGER NOT NULL CHECK(correct_answers >= 0),
    score_pct REAL NOT NULL CHECK(score_pct >= 0.0 AND score_pct <= 100.0),
    time_spent_seconds REAL NOT NULL CHECK(time_spent_seconds >= 0.0),
    answers_json TEXT NOT NULL,
    completed_at TEXT NOT NULL,
    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
    FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE,
    FOREIGN KEY (topic_id) REFERENCES topics(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS student_progress (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    subject_id INTEGER NOT NULL,
    topic_id INTEGER NOT NULL,
    mastery_score REAL NOT NULL DEFAULT 0.25 CHECK(mastery_score >= 0.0 AND mastery_score <= 1.0),
    attempts_count INTEGER NOT NULL DEFAULT 0,
    questions_answered INTEGER NOT NULL DEFAULT 0,
    questions_correct INTEGER NOT NULL DEFAULT 0,
    last_difficulty TEXT NOT NULL DEFAULT 'Easy' CHECK(last_difficulty IN ('Easy', 'Medium', 'Hard', 'Mixed')),
    last_accuracy REAL NOT NULL DEFAULT 0.0,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
    FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE,
    FOREIGN KEY (topic_id) REFERENCES topics(id) ON DELETE CASCADE,
    UNIQUE(student_id, topic_id)
);

CREATE TABLE IF NOT EXISTS recommendations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    quiz_attempt_id INTEGER,
    algorithm TEXT NOT NULL,
    action_id INTEGER NOT NULL,
    recommended_subject_id INTEGER NOT NULL,
    recommended_topic_id INTEGER,
    recommended_difficulty TEXT NOT NULL CHECK(recommended_difficulty IN ('Easy', 'Medium', 'Hard')),
    confidence_score REAL,
    reason TEXT NOT NULL,
    state_snapshot_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
    FOREIGN KEY (quiz_attempt_id) REFERENCES quiz_attempts(id) ON DELETE SET NULL,
    FOREIGN KEY (recommended_subject_id) REFERENCES subjects(id) ON DELETE CASCADE,
    FOREIGN KEY (recommended_topic_id) REFERENCES topics(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS training_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_uid TEXT UNIQUE NOT NULL,
    algorithm TEXT NOT NULL,
    seed INTEGER NOT NULL,
    episodes_or_timesteps INTEGER NOT NULL,
    mean_reward REAL NOT NULL,
    std_reward REAL,
    mean_accuracy REAL,
    mean_mastery_gain REAL,
    training_time_seconds REAL NOT NULL,
    model_path TEXT,
    metrics_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_topics_subject ON topics(subject_id);
CREATE INDEX IF NOT EXISTS idx_questions_lookup ON questions(subject_id, topic_id, difficulty);
CREATE INDEX IF NOT EXISTS idx_quiz_attempts_student ON quiz_attempts(student_id, completed_at DESC);
CREATE INDEX IF NOT EXISTS idx_quiz_attempts_topic ON quiz_attempts(student_id, topic_id);
CREATE INDEX IF NOT EXISTS idx_student_progress_student ON student_progress(student_id, subject_id);
CREATE INDEX IF NOT EXISTS idx_recommendations_student ON recommendations(student_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_training_runs_algo ON training_runs(algorithm, created_at DESC);
"""


def initialize_database(
    db_path: str | Path | None = None,
    questions_path: str | Path | None = None,
) -> Path:
    """Create database tables, indexes, and seed subjects, topics, and questions."""
    resolved_db = resolve_db_path(db_path)
    q_path = Path(questions_path) if questions_path is not None else DEFAULT_QUESTIONS_PATH

    with get_connection(resolved_db) as conn:
        conn.executescript(SCHEMA_SQL)
        if q_path.exists():
            seed_question_bank(conn, q_path)

    return resolved_db


def seed_question_bank(conn: sqlite3.Connection, questions_path: Path) -> int:
    """Seed subjects, topics, and questions idempotently from a JSON file."""
    payload = json.loads(questions_path.read_text(encoding="utf-8"))
    now = utc_now_iso()

    subject_ids: dict[str, int] = {}
    topic_ids: dict[tuple[str, str], int] = {}

    for subj in payload.get("subjects", []):
        name = subj["name"].strip()
        conn.execute(
            """
            INSERT INTO subjects (name, description, icon)
            VALUES (?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                description = excluded.description,
                icon = excluded.icon
            """,
            (name, subj.get("description", ""), subj.get("icon", "")),
        )
        row = conn.execute("SELECT id FROM subjects WHERE name = ?", (name,)).fetchone()
        subj_id = int(row["id"])
        subject_ids[name] = subj_id

        for topic_name in subj.get("topics", []):
            t_clean = topic_name.strip()
            conn.execute(
                """
                INSERT INTO topics (subject_id, name, description)
                VALUES (?, ?, ?)
                ON CONFLICT(subject_id, name) DO NOTHING
                """,
                (subj_id, t_clean, f"{t_clean} in {name}"),
            )
            t_row = conn.execute(
                "SELECT id FROM topics WHERE subject_id = ? AND name = ?",
                (subj_id, t_clean),
            ).fetchone()
            topic_ids[(name, t_clean)] = int(t_row["id"])

    inserted = 0
    for q in payload.get("questions", []):
        subj_name = q["subject"].strip()
        topic_name = q["topic"].strip()
        difficulty = q["difficulty"].strip()
        options = q["options"]
        correct_answer = q["correct_answer"]

        if len(options) != 4:
            raise ValueError(f"Question must have exactly 4 options: {q['question_text']}")
        if correct_answer not in options:
            raise ValueError(f"Correct answer must match one of the 4 options: {q['question_text']}")

        if subj_name not in subject_ids:
            conn.execute(
                "INSERT OR IGNORE INTO subjects (name, description, icon) VALUES (?, '', '')",
                (subj_name,),
            )
            s_row = conn.execute("SELECT id FROM subjects WHERE name = ?", (subj_name,)).fetchone()
            subject_ids[subj_name] = int(s_row["id"])

        subj_id = subject_ids[subj_name]
        if (subj_name, topic_name) not in topic_ids:
            conn.execute(
                "INSERT OR IGNORE INTO topics (subject_id, name, description) VALUES (?, ?, '')",
                (subj_id, topic_name),
            )
            t_row = conn.execute(
                "SELECT id FROM topics WHERE subject_id = ? AND name = ?",
                (subj_id, topic_name),
            ).fetchone()
            topic_ids[(subj_name, topic_name)] = int(t_row["id"])

        topic_id = topic_ids[(subj_name, topic_name)]
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO questions (
                subject_id, topic_id, difficulty, question_text,
                options_json, correct_answer, explanation, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                subj_id,
                topic_id,
                difficulty,
                q["question_text"].strip(),
                json.dumps(options),
                correct_answer,
                q["explanation"].strip(),
                now,
            ),
        )
        inserted += cursor.rowcount

    return inserted


def add_question(
    subject_name: str,
    topic_name: str,
    difficulty: str,
    question_text: str,
    options: list[str],
    correct_answer: str,
    explanation: str,
    db_path: str | Path | None = None,
) -> int:
    """Allow developers/admins to add a new question to the SQLite question bank."""
    if difficulty not in ("Easy", "Medium", "Hard"):
        raise ValueError("Difficulty must be 'Easy', 'Medium', or 'Hard'.")
    cleaned_options = [opt.strip() for opt in options if opt.strip()]
    if len(cleaned_options) != 4:
        raise ValueError("Exactly 4 non-empty answer choices are required.")
    if correct_answer.strip() not in cleaned_options:
        raise ValueError("Correct answer must exactly match one of the 4 options.")
    if not question_text.strip() or not explanation.strip():
        raise ValueError("Question text and explanation cannot be empty.")

    with get_connection(db_path) as conn:
        subj_row = conn.execute(
            "SELECT id FROM subjects WHERE name = ?", (subject_name.strip(),)
        ).fetchone()
        if not subj_row:
            raise ValueError(f"Unknown subject: {subject_name}")
        subject_id = int(subj_row["id"])

        conn.execute(
            "INSERT OR IGNORE INTO topics (subject_id, name, description) VALUES (?, ?, ?)",
            (subject_id, topic_name.strip(), f"{topic_name.strip()} in {subject_name.strip()}"),
        )
        topic_row = conn.execute(
            "SELECT id FROM topics WHERE subject_id = ? AND name = ?",
            (subject_id, topic_name.strip()),
        ).fetchone()
        topic_id = int(topic_row["id"])

        cursor = conn.execute(
            """
            INSERT INTO questions (
                subject_id, topic_id, difficulty, question_text,
                options_json, correct_answer, explanation, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                subject_id,
                topic_id,
                difficulty,
                question_text.strip(),
                json.dumps(cleaned_options),
                correct_answer.strip(),
                explanation.strip(),
                utc_now_iso(),
            ),
        )
        return int(cursor.lastrowid)


def list_subjects(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return all subjects ordered by id."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, name, description, icon FROM subjects ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]


def list_topics(
    subject_id: int | None = None, db_path: str | Path | None = None
) -> list[dict[str, Any]]:
    """Return topics, optionally filtered by subject_id."""
    with get_connection(db_path) as conn:
        if subject_id is not None:
            rows = conn.execute(
                """
                SELECT t.id, t.subject_id, s.name AS subject_name, t.name, t.description
                FROM topics t
                JOIN subjects s ON s.id = t.subject_id
                WHERE t.subject_id = ?
                ORDER BY t.id
                """,
                (subject_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT t.id, t.subject_id, s.name AS subject_name, t.name, t.description
                FROM topics t
                JOIN subjects s ON s.id = t.subject_id
                ORDER BY t.subject_id, t.id
                """
            ).fetchall()
        return [dict(r) for r in rows]
