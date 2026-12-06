"""AdaptiveLearn AI — Personalized Multi-Subject Learning System Using RL."""

from __future__ import annotations

import html
import json
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from gymnasium.utils.env_checker import check_env as gym_check_env
from stable_baselines3.common.env_checker import check_env as sb3_check_env

from agents.dqn_agent import DEFAULT_DQN_MODEL_PATH, DEFAULT_TB_LOG_DIR, DQNAgentWrapper
from agents.evaluate import DEFAULT_COMPARISON_PATH, compare_algorithms
from agents.q_learning import DEFAULT_Q_MODEL_PATH, QLearningAgent
from agents.train import RESULTS_DIR, train_and_compare_all, train_dqn, train_q_learning
from dashboard.analytics import (
    create_matplotlib_reward_chart,
    plot_action_q_values,
    plot_algorithm_comparison,
    plot_quiz_accuracy_trend,
    plot_recommendation_distribution,
    plot_student_progress_over_time,
    plot_subject_mastery_bar,
    plot_topic_performance,
    plot_training_metrics_curve,
    plot_training_reward_curve,
)
from data.database import (
    add_question,
    initialize_database,
    list_subjects,
    list_topics,
)
from environment.learning_env import DIFFICULTIES, NUM_ACTIONS, SUBJECTS, LearningEnv, action_label
from services.analytics import (
    get_admin_overview_stats,
    get_all_questions_list,
    get_question_bank_overview,
    get_recommendation_distribution,
    get_recommendation_history,
    get_student_dashboard_stats,
    get_subject_mastery_summary,
    get_topic_performance,
    get_training_runs,
)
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
from services.quiz_service import (
    get_quiz_questions,
    get_student_quiz_history,
    submit_quiz_attempt,
)
from services.recommendation import (
    compare_agent_recommendations,
    generate_recommendation,
)

st.set_page_config(
    page_title="AdaptiveLearn AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main {
        background-color: #F8FAFC;
    }
    .al-hero {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 55%, #0D9488 100%);
        color: #FFFFFF;
        padding: 1.5rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 6px 20px rgba(30, 58, 138, 0.16);
    }
    .al-hero h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .al-hero p {
        margin: 0.35rem 0 0 0;
        font-size: 0.98rem;
        color: #E2E8F0;
    }
    .al-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .al-card h3, .al-card h4 {
        margin-top: 0;
        color: #0F172A;
    }
    .al-kpi {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #2563EB;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    .al-kpi-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .al-kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 0.15rem;
    }
    .al-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .al-badge-easy { background-color: #DCFCE7; color: #166534; }
    .al-badge-medium { background-color: #FEF3C7; color: #92400E; }
    .al-badge-hard { background-color: #FEE2E2; color: #991B1B; }
    .al-badge-info { background-color: #DBEAFE; color: #1E40AF; }
</style>
"""


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "user": None,
        "student_page": "Home Dashboard",
        "admin_page": "Student Statistics",
        "selected_subject_id": None,
        "selected_subject_name": None,
        "selected_topic_id": None,
        "selected_topic_name": None,
        "selected_difficulty": "Mixed",
        "quiz_questions": [],
        "quiz_start_time": None,
        "last_quiz_result": None,
        "last_recommendation": None,
        "preferred_rl_algo": "dqn",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _e(value: Any) -> str:
    """Escape dynamic text before interpolating into HTML blocks."""
    return html.escape(str(value or ""))


def _difficulty_badge(diff: str) -> str:
    cls = {
        "Easy": "al-badge-easy",
        "Medium": "al-badge-medium",
        "Hard": "al-badge-hard",
    }.get(diff, "al-badge-info")
    return f'<span class="al-badge {cls}">{_e(diff)}</span>'


def _kpi_card(label: str, value: str, border_color: str = "#2563EB") -> None:
    st.markdown(
        f"""
        <div class="al-kpi" style="border-left-color: {border_color};">
            <div class="al-kpi-label">{_e(label)}</div>
            <div class="al-kpi-value">{_e(value)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _start_quiz_flow(
    student_id: int,
    subject_id: int,
    subject_name: str,
    topic_id: int,
    topic_name: str,
    difficulty: str,
    count: int = 4,
) -> None:
    questions = get_quiz_questions(
        student_id=student_id,
        subject_id=subject_id,
        topic_id=topic_id,
        difficulty=difficulty,
        count=count,
    )
    if not questions:
        st.warning("No questions found for this topic yet.")
        return
    st.session_state["selected_subject_id"] = subject_id
    st.session_state["selected_subject_name"] = subject_name
    st.session_state["selected_topic_id"] = topic_id
    st.session_state["selected_topic_name"] = topic_name
    st.session_state["selected_difficulty"] = difficulty
    st.session_state["quiz_questions"] = questions
    st.session_state["quiz_start_time"] = time.perf_counter()
    st.session_state["student_page"] = "Interactive Quiz"
    st.rerun()


def _logout() -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()


# ==============================================================================
# 1. AUTHENTICATION & ACCESS PAGE
# ==============================================================================
def render_auth_page() -> None:
    st.markdown(
        """
        <div class="al-hero">
            <h1>🎓 AdaptiveLearn AI</h1>
            <p>Personalized Multi-Subject Learning System Powered by Q-Learning &amp; Deep Q-Networks (DQN)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_login, tab_register, tab_admin = st.tabs(
        ["🔐 Student Sign In", "📝 Student Registration", "🛠️ Developer / Admin Console"]
    )

    with tab_login:
        st.subheader("Sign in to your Student Account")
        with st.form("student_login_form"):
            identifier = st.text_input("Username or Email", placeholder="alex_student")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign In", type="primary", width="stretch")
            if submitted:
                try:
                    user = authenticate_student(identifier, password)
                    if user["role"] != "student":
                        st.error("This is an admin account. Please sign in under Developer / Admin Console.")
                    else:
                        st.session_state["user"] = user
                        st.session_state["student_page"] = "Home Dashboard"
                        st.rerun()
                except AuthError as exc:
                    st.error(str(exc))

    with tab_register:
        st.subheader("Create a New Student Account")
        with st.form("student_register_form"):
            col1, col2 = st.columns(2)
            with col1:
                reg_username = st.text_input("Username", placeholder="e.g., maya_chen")
                reg_fullname = st.text_input("Full Name", placeholder="e.g., Maya Chen")
                reg_email = st.text_input("Email", placeholder="maya@example.com")
            with col2:
                reg_password = st.text_input("Password (min 6 chars)", type="password")
                reg_confirm = st.text_input("Confirm Password", type="password")
                reg_diff = st.selectbox("Starting Preference", ["Easy", "Medium", "Hard"], index=1)
            reg_goal = st.text_input(
                "Learning Goal (optional)",
                placeholder="e.g., Master Python and Machine Learning fundamentals",
            )
            reg_submit = st.form_submit_button("Create Student Account", type="primary", width="stretch")
            if reg_submit:
                if reg_password != reg_confirm:
                    st.error("Passwords do not match.")
                else:
                    try:
                        user = register_student(
                            username=reg_username,
                            full_name=reg_fullname,
                            email=reg_email,
                            password=reg_password,
                            learning_goal=reg_goal,
                            preferred_difficulty=reg_diff,
                            role="student",
                        )
                        st.session_state["user"] = user
                        st.session_state["student_page"] = "Home Dashboard"
                        st.success(f"Account created! Your Student ID is {user['student_uid']}.")
                        st.rerun()
                    except AuthError as exc:
                        st.error(str(exc))

    with tab_admin:
        st.subheader("Developer / Admin Console Access")
        st.info(
            "Developer pages (RL training, algorithm comparison, question bank management, "
            "and aggregate statistics) are separated from student learning pages."
        )
        admin_mode = st.radio(
            "Action",
            ["Sign In as Developer/Admin", "Register Developer/Admin Account"],
            horizontal=True,
        )
        if admin_mode == "Sign In as Developer/Admin":
            with st.form("admin_login_form"):
                adm_user = st.text_input("Admin Username or Email")
                adm_pass = st.text_input("Admin Password", type="password")
                adm_submit = st.form_submit_button("Enter Developer Console", type="primary")
                if adm_submit:
                    try:
                        user = authenticate_student(adm_user, adm_pass)
                        if user["role"] != "admin":
                            st.error("Student accounts cannot access the Developer / Admin Console.")
                        else:
                            st.session_state["user"] = user
                            st.session_state["admin_page"] = "Student Statistics"
                            st.rerun()
                    except AuthError as exc:
                        st.error(str(exc))
        else:
            admin_exists = has_admin_account()
            key_configured = bool(os.environ.get("ADAPTIVELEARN_ADMIN_KEY"))
            if admin_exists and not key_configured:
                st.warning(
                    "An administrator account already exists. To prevent unauthorized elevation, "
                    "set the `ADAPTIVELEARN_ADMIN_KEY` environment variable before creating another admin."
                )
            with st.form("admin_register_form"):
                a_username = st.text_input("Admin Username", placeholder="dev_admin")
                a_name = st.text_input("Full Name", placeholder="Lead ML Engineer")
                a_email = st.text_input("Email", placeholder="admin@adaptivelearn.local")
                a_pass = st.text_input("Password (min 6 chars)", type="password")
                a_setup_key = st.text_input(
                    "Admin Setup Key (required if ADAPTIVELEARN_ADMIN_KEY is set)",
                    type="password",
                )
                a_submit = st.form_submit_button("Create Admin Account", type="primary")
                if a_submit:
                    try:
                        user = register_admin_account(
                            username=a_username,
                            full_name=a_name,
                            email=a_email,
                            password=a_pass,
                            setup_key=a_setup_key,
                        )
                        st.session_state["user"] = user
                        st.session_state["admin_page"] = "Student Statistics"
                        st.rerun()
                    except AuthError as exc:
                        st.error(str(exc))


# ==============================================================================
# STUDENT PAGES (10 PAGES TOTAL INCLUDING AUTH)
# ==============================================================================
def render_student_home(user: dict[str, Any]) -> None:
    st.markdown(
        f"""
        <div class="al-hero">
            <h1>Welcome back, {_e(user['full_name'])}!</h1>
            <p>Student ID: <strong>{_e(user['student_uid'])}</strong> · Goal: {_e(user['learning_goal'] or 'Build mastery across all subjects')}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stats = get_student_dashboard_stats(user["id"])
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _kpi_card("Overall Mastery", f"{stats['overall_mastery']:.1f}%", "#2563EB")
    with c2:
        _kpi_card("Quizzes Completed", str(stats["total_quizzes"]), "#0D9488")
    with c3:
        _kpi_card("Average Score", f"{stats['avg_score']:.1f}%", "#7C3AED")
    with c4:
        _kpi_card("Questions Answered", str(stats["total_questions"]), "#F59E0B")

    st.markdown("<br/>", unsafe_allow_html=True)
    left, right = st.columns([1.35, 1])

    with left:
        subj_summary = get_subject_mastery_summary(user["id"])
        fig = plot_subject_mastery_bar(subj_summary)
        if fig:
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("No subject mastery data available yet.")

    with right:
        st.markdown('<div class="al-card"><h4>🤖 Next AI Recommendation</h4>', unsafe_allow_html=True)
        algo = st.selectbox(
            "Recommendation Engine",
            options=["dqn", "q_learning"],
            format_func=lambda x: "Deep Q-Network (DQN)" if x == "dqn" else "Tabular Q-Learning",
            index=0 if st.session_state["preferred_rl_algo"] == "dqn" else 1,
            key="home_algo_select",
        )
        st.session_state["preferred_rl_algo"] = algo

        if st.button("Get Fresh AI Recommendation", type="primary", width="stretch"):
            rec = generate_recommendation(user["id"], algorithm=algo, save_to_db=True)
            st.session_state["last_recommendation"] = rec

        rec = st.session_state.get("last_recommendation")
        if not rec:
            history = get_recommendation_history(user["id"], limit=1)
            if history:
                h = history[0]
                rec = {
                    "subject_id": h["recommended_subject_id"],
                    "subject_name": h["subject_name"],
                    "topic_id": h["recommended_topic_id"],
                    "topic_name": h["topic_name"],
                    "difficulty": h["recommended_difficulty"],
                    "algorithm_label": h["algorithm"].upper(),
                    "reason": h["reason"],
                }

        if rec:
            st.markdown(
                f"**Subject:** {rec['subject_name']}  \n"
                f"**Topic:** {rec['topic_name']}  \n"
                f"**Difficulty:** {_difficulty_badge(rec['difficulty'])}",
                unsafe_allow_html=True,
            )
            st.caption(rec["reason"])
            if rec.get("topic_id"):
                if st.button("Launch Recommended Quiz →", width="stretch"):
                    _start_quiz_flow(
                        student_id=user["id"],
                        subject_id=rec["subject_id"],
                        subject_name=rec["subject_name"],
                        topic_id=rec["topic_id"],
                        topic_name=rec["topic_name"],
                        difficulty=rec["difficulty"],
                    )
        else:
            st.info("Take a quiz or click 'Get Fresh AI Recommendation' to receive a personalized study path.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("Recent Quiz Activity")
    attempts = get_student_quiz_history(user["id"], limit=5)
    if not attempts:
        st.info("You haven't completed a quiz yet. Go to **Subject Selection** to start your first quiz!")
    else:
        df = pd.DataFrame(attempts)[
            ["subject_name", "topic_name", "difficulty", "correct_answers", "total_questions", "score_pct", "time_spent_seconds", "completed_at"]
        ]
        df.columns = ["Subject", "Topic", "Difficulty", "Correct", "Total", "Score (%)", "Time (s)", "Completed At"]
        st.dataframe(df, width="stretch", hide_index=True)


def render_subject_selection(user: dict[str, Any]) -> None:
    st.header("📚 Subject Selection")
    st.write("Choose an academic subject to browse its topics and practice quizzes.")

    subjects = list_subjects()
    summary = {s["subject_id"]: s for s in get_subject_mastery_summary(user["id"])}
    topics_all = list_topics()

    cols = st.columns(2)
    for idx, subj in enumerate(subjects):
        sid = subj["id"]
        s_stat = summary.get(sid, {})
        mastery_pct = float(s_stat.get("avg_mastery", 0.25)) * 100.0
        subj_topics = [t for t in topics_all if t["subject_id"] == sid]

        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="al-card">
                    <h3>{_e(subj['icon'])} {_e(subj['name'])}</h3>
                    <p style="color:#475569; font-size:0.94rem;">{_e(subj['description'])}</p>
                    <p><strong>Current Mastery:</strong> {mastery_pct:.1f}% · <strong>Topics:</strong> {len(subj_topics)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(1.0, mastery_pct / 100.0))
            if st.button(f"Explore {subj['name']} Topics", key=f"subj_btn_{sid}", width="stretch"):
                st.session_state["selected_subject_id"] = sid
                st.session_state["selected_subject_name"] = subj["name"]
                st.session_state["student_page"] = "Topic Selection"
                st.rerun()


def render_topic_selection(user: dict[str, Any]) -> None:
    st.header("🎯 Topic Selection")
    subjects = list_subjects()
    if not subjects:
        st.warning("No subjects configured.")
        return

    subj_names = {s["id"]: s["name"] for s in subjects}
    default_sid = st.session_state.get("selected_subject_id") or subjects[0]["id"]
    if default_sid not in subj_names:
        default_sid = subjects[0]["id"]

    chosen_sid = st.selectbox(
        "Subject",
        options=list(subj_names.keys()),
        format_func=lambda sid: subj_names[sid],
        index=list(subj_names.keys()).index(default_sid),
    )
    st.session_state["selected_subject_id"] = chosen_sid
    st.session_state["selected_subject_name"] = subj_names[chosen_sid]

    topic_perf = [
        t for t in get_topic_performance(user["id"]) if t["subject_id"] == chosen_sid
    ]

    difficulty_choice = st.radio(
        "Select Quiz Difficulty",
        ["Mixed", "Easy", "Medium", "Hard"],
        horizontal=True,
        help="Mixed adapts across available difficulties while prioritizing unseen questions.",
    )
    question_count = st.slider("Number of Questions", min_value=2, max_value=6, value=4)

    st.markdown("---")
    cols = st.columns(2)
    for idx, t in enumerate(topic_perf):
        mastery_pct = float(t["mastery_score"]) * 100.0
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="al-card">
                    <h4>{_e(t['topic_name'])}</h4>
                    <p style="color:#475569;">
                        Mastery: <strong>{mastery_pct:.1f}%</strong> ·
                        Attempts: <strong>{t['attempts_count']}</strong> ·
                        Last Accuracy: <strong>{float(t['last_accuracy']) * 100:.0f}%</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(1.0, mastery_pct / 100.0))
            if st.button(
                f"Start {t['topic_name']} Quiz",
                key=f"start_topic_{t['topic_id']}",
                type="primary",
                width="stretch",
            ):
                _start_quiz_flow(
                    student_id=user["id"],
                    subject_id=chosen_sid,
                    subject_name=subj_names[chosen_sid],
                    topic_id=t["topic_id"],
                    topic_name=t["topic_name"],
                    difficulty=difficulty_choice,
                    count=question_count,
                )


def render_interactive_quiz(user: dict[str, Any]) -> None:
    st.header("✍️ Interactive Quiz")
    questions = st.session_state.get("quiz_questions") or []
    if not questions:
        st.info("No active quiz session. Select a subject and topic to start a quiz.")
        if st.button("Go to Topic Selection", type="primary"):
            st.session_state["student_page"] = "Topic Selection"
            st.rerun()
        return

    subj_name = st.session_state.get("selected_subject_name", "")
    topic_name = st.session_state.get("selected_topic_name", "")
    diff_label = st.session_state.get("selected_difficulty", "Mixed")

    st.markdown(
        f"**Subject:** {subj_name} · **Topic:** {topic_name} · "
        f"**Difficulty Mode:** {_difficulty_badge(diff_label)} · "
        f"**Questions:** {len(questions)}",
        unsafe_allow_html=True,
    )

    with st.form("interactive_quiz_form"):
        responses: list[dict[str, Any]] = []
        for idx, q in enumerate(questions, start=1):
            st.markdown(
                f"""
                <div class="al-card">
                    <div style="margin-bottom:0.4rem;">
                        <strong>Question {idx} of {len(questions)}</strong> &nbsp; {_difficulty_badge(q['difficulty'])}
                    </div>
                    <p style="font-size:1.03rem; color:#0F172A;">{_e(q['question_text'])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            choice = st.radio(
                f"Select answer for Question {idx}",
                options=q["options"],
                index=None,
                key=f"quiz_q_{q['id']}_{idx}",
                label_visibility="collapsed",
            )
            responses.append({"question_id": q["id"], "selected_answer": choice})

        submitted = st.form_submit_button("Submit Quiz", type="primary", width="stretch")
        if submitted:
            unanswered = [i + 1 for i, r in enumerate(responses) if r["selected_answer"] is None]
            if unanswered:
                st.warning(f"Please answer all questions before submitting (missing: {unanswered}).")
            else:
                start_t = st.session_state.get("quiz_start_time")
                elapsed = max(1.0, time.perf_counter() - start_t) if start_t else 10.0

                result = submit_quiz_attempt(
                    student_id=user["id"],
                    subject_id=st.session_state["selected_subject_id"],
                    topic_id=st.session_state["selected_topic_id"],
                    difficulty=diff_label,
                    submitted_answers=responses,
                    time_spent_seconds=elapsed,
                )
                st.session_state["last_quiz_result"] = result

                # Automatically trigger post-quiz RL recommendation (quiz works independently if fallback needed)
                algo = st.session_state.get("preferred_rl_algo", "dqn")
                rec = generate_recommendation(
                    student_id=user["id"],
                    algorithm=algo,
                    quiz_attempt_id=result["attempt_id"],
                    save_to_db=True,
                )
                st.session_state["last_recommendation"] = rec
                st.session_state["quiz_questions"] = []
                st.session_state["student_page"] = "Quiz Results"
                st.rerun()


def render_quiz_results(user: dict[str, Any]) -> None:
    st.header("📊 Quiz Results & Feedback")
    result = st.session_state.get("last_quiz_result")
    if not result:
        history = get_student_quiz_history(user["id"], limit=1)
        if not history:
            st.info("Complete a quiz first to view your results and explanations.")
            return
        latest = history[0]
        result = {
            "subject_name": latest["subject_name"],
            "topic_name": latest["topic_name"],
            "difficulty": latest["difficulty"],
            "correct_answers": latest["correct_answers"],
            "total_questions": latest["total_questions"],
            "score_pct": latest["score_pct"],
            "time_spent_seconds": latest["time_spent_seconds"],
            "mastery_before": None,
            "mastery_after": None,
            "mastery_delta": None,
            "feedback": latest["feedback"],
        }

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _kpi_card("Score", f"{result['score_pct']:.1f}%", "#2563EB")
    with c2:
        _kpi_card("Correct Answers", f"{result['correct_answers']} / {result['total_questions']}", "#0D9488")
    with c3:
        _kpi_card("Time Spent", f"{result['time_spent_seconds']:.1f} s", "#7C3AED")
    with c4:
        if result.get("mastery_after") is not None:
            delta_pp = result["mastery_delta"] * 100.0
            sign = "+" if delta_pp >= 0 else ""
            _kpi_card("Topic Mastery", f"{result['mastery_after'] * 100:.1f}% ({sign}{delta_pp:.1f}%)", "#F59E0B")
        else:
            _kpi_card("Difficulty", result["difficulty"], "#F59E0B")

    st.subheader("Question-by-Question Review")
    for idx, item in enumerate(result["feedback"], start=1):
        status = "✅ Correct" if item["is_correct"] else "❌ Incorrect"
        border = "#10B981" if item["is_correct"] else "#EF4444"
        st.markdown(
            f"""
            <div class="al-card" style="border-left: 5px solid {border};">
                <p><strong>Q{idx}. {_e(item['question_text'])}</strong> — <strong>{status}</strong></p>
                <p>Your Answer: <code>{_e(item['selected_answer'])}</code> | Correct Answer: <code>{_e(item['correct_answer'])}</code></p>
                <p style="color:#334155;"><em>Explanation:</em> {_e(item['explanation'])}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    rec = st.session_state.get("last_recommendation")
    if not rec:
        rec_hist = get_recommendation_history(user["id"], limit=1)
        if rec_hist:
            h = rec_hist[0]
            rec = {
                "subject_id": h["recommended_subject_id"],
                "subject_name": h["subject_name"],
                "topic_id": h["recommended_topic_id"],
                "topic_name": h["topic_name"],
                "difficulty": h["recommended_difficulty"],
                "reason": h["reason"],
            }
    if rec:
        st.subheader("🤖 Personalized Next Step Recommended by AI")
        st.markdown(
            f"""
            <div class="al-card" style="border-left: 5px solid #2563EB;">
                <h4>{_e(rec['subject_name'])} — {_e(rec['topic_name'])} ({_e(rec['difficulty'])})</h4>
                <p>{_e(rec['reason'])}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Start Recommended Quiz Now →", type="primary"):
            _start_quiz_flow(
                student_id=user["id"],
                subject_id=rec["subject_id"],
                subject_name=rec["subject_name"],
                topic_id=rec["topic_id"],
                topic_name=rec["topic_name"],
                difficulty=rec["difficulty"],
            )


def render_ai_recommendations(user: dict[str, Any]) -> None:
    st.header("🤖 Personalized AI Recommendations")
    st.write(
        "Our Reinforcement Learning agents analyze your subject masteries, recent quiz accuracy, "
        "difficulty history, and learning progress to recommend your optimal next challenge."
    )

    col_ctrl1, col_ctrl2 = st.columns([1, 1])
    with col_ctrl1:
        algo = st.selectbox(
            "Select RL Agent",
            options=["dqn", "q_learning"],
            format_func=lambda x: "Deep Q-Network (DQN)" if x == "dqn" else "Tabular Q-Learning",
            index=0 if st.session_state["preferred_rl_algo"] == "dqn" else 1,
        )
        st.session_state["preferred_rl_algo"] = algo
    with col_ctrl2:
        st.write("")
        st.write("")
        gen_btn = st.button("Generate & Save Recommendation", type="primary", width="stretch")

    if gen_btn:
        rec = generate_recommendation(user["id"], algorithm=algo, save_to_db=True)
        st.session_state["last_recommendation"] = rec

    comp = compare_agent_recommendations(user["id"])
    c1, c2 = st.columns(2)
    for col, key, title in [
        (c1, "q_learning", "Tabular Q-Learning Recommendation"),
        (c2, "dqn", "Deep Q-Network (DQN) Recommendation"),
    ]:
        r = comp[key]
        with col:
            st.markdown(
                f"""
                <div class="al-card">
                    <h4>{_e(title)}</h4>
                    <p><strong>Subject:</strong> {_e(r['subject_name'])}</p>
                    <p><strong>Topic:</strong> {_e(r['topic_name'])} (Mastery: {r['topic_mastery']:.0%})</p>
                    <p><strong>Difficulty:</strong> {_difficulty_badge(r['difficulty'])}</p>
                    <p style="color:#475569; font-size:0.92rem;">{_e(r['reason'])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(f"Practice with {key.upper()}", key=f"practice_{key}", width="stretch"):
                _start_quiz_flow(
                    student_id=user["id"],
                    subject_id=r["subject_id"],
                    subject_name=r["subject_name"],
                    topic_id=r["topic_id"],
                    topic_name=r["topic_name"],
                    difficulty=r["difficulty"],
                )

    if comp["same_action"]:
        st.success("Agreement: Both Q-Learning and DQN selected the exact same subject and difficulty!")
    else:
        st.info(
            "Policy Divergence: Q-Learning and DQN proposed different next steps — "
            "this reflects tabular discretization vs. deep neural value approximation."
        )

    selected_rec = comp[algo]
    if selected_rec.get("q_values"):
        labels = [action_label(i) for i in range(NUM_ACTIONS)]
        fig_qvals = plot_action_q_values(
            q_values=selected_rec["q_values"],
            action_labels=labels,
            chosen_action=selected_rec["action_id"],
            title=f"{selected_rec['algorithm_label']} Action Q-Values for Your Current State",
        )
        if fig_qvals:
            st.plotly_chart(fig_qvals, width="stretch")

    st.subheader("Your Saved Recommendation History")
    history = get_recommendation_history(user["id"], limit=20)
    if not history:
        st.info("No recommendations saved yet. Complete a quiz or click 'Generate & Save Recommendation'.")
    else:
        df = pd.DataFrame(history)[
            ["created_at", "algorithm", "subject_name", "topic_name", "recommended_difficulty", "reason"]
        ]
        df.columns = ["Timestamp", "Algorithm", "Subject", "Topic", "Difficulty", "Reasoning"]
        st.dataframe(df, width="stretch", hide_index=True)


def render_learning_progress(user: dict[str, Any]) -> None:
    st.header("📈 Learning Progress & Mastery")

    subj_summary = get_subject_mastery_summary(user["id"])
    topic_perf = get_topic_performance(user["id"])
    attempts = get_student_quiz_history(user["id"], limit=100)

    c1, c2 = st.columns(2)
    with c1:
        fig_subj = plot_subject_mastery_bar(subj_summary)
        if fig_subj:
            st.plotly_chart(fig_subj, width="stretch")
        else:
            st.info("No subject mastery data available yet.")
    with c2:
        fig_acc = plot_quiz_accuracy_trend(attempts)
        if fig_acc:
            st.plotly_chart(fig_acc, width="stretch")
        else:
            st.info("Complete at least one quiz to view your accuracy trend.")

    fig_prog = plot_student_progress_over_time(attempts)
    if fig_prog:
        st.plotly_chart(fig_prog, width="stretch")
    else:
        st.info("Your progress-over-time chart will appear after your first completed quiz.")

    fig_topics = plot_topic_performance(topic_perf)
    if fig_topics:
        st.plotly_chart(fig_topics, width="stretch")


def render_learning_history(user: dict[str, Any]) -> None:
    st.header("🗂️ Learning History")
    attempts = get_student_quiz_history(user["id"], limit=100)
    if not attempts:
        st.info("No quiz attempts recorded yet. Your private learning history will appear here.")
        return

    subjects_filter = ["All"] + sorted({a["subject_name"] for a in attempts})
    chosen_subj = st.selectbox("Filter by Subject", subjects_filter)
    filtered = (
        attempts if chosen_subj == "All" else [a for a in attempts if a["subject_name"] == chosen_subj]
    )

    df = pd.DataFrame(filtered)[
        ["completed_at", "subject_name", "topic_name", "difficulty", "correct_answers", "total_questions", "score_pct", "time_spent_seconds"]
    ]
    df.columns = ["Date", "Subject", "Topic", "Difficulty", "Correct", "Total", "Score (%)", "Time (s)"]
    st.dataframe(df, width="stretch", hide_index=True)

    st.subheader("Inspect Past Quiz Answers")
    for idx, att in enumerate(filtered[:10]):
        with st.expander(
            f"{att['completed_at']} · {att['subject_name']} / {att['topic_name']} "
            f"({att['score_pct']:.0f}%)"
        ):
            for q_idx, item in enumerate(att["feedback"], start=1):
                mark = "✅" if item["is_correct"] else "❌"
                st.markdown(
                    f"{mark} **Q{q_idx}:** {item['question_text']}  \n"
                    f"Your answer: `{item['selected_answer']}` | Correct: `{item['correct_answer']}`  \n"
                    f"*{item['explanation']}*"
                )


def render_student_profile(user: dict[str, Any]) -> None:
    st.header("👤 Student Profile")
    fresh = get_student_profile(user["id"], requesting_student_id=user["id"])
    st.session_state["user"] = fresh

    st.markdown(
        f"""
        <div class="al-card">
            <p><strong>Student UID:</strong> <code>{_e(fresh['student_uid'])}</code></p>
            <p><strong>Username:</strong> {_e(fresh['username'])}</p>
            <p><strong>Email:</strong> {_e(fresh['email'])}</p>
            <p><strong>Member Since:</strong> {_e(fresh['created_at'])}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Update Profile")
        with st.form("update_profile_form"):
            new_name = st.text_input("Full Name", value=fresh["full_name"])
            new_goal = st.text_input("Learning Goal", value=fresh["learning_goal"])
            new_diff = st.selectbox(
                "Preferred Difficulty",
                ["Easy", "Medium", "Hard"],
                index=["Easy", "Medium", "Hard"].index(fresh["preferred_difficulty"]),
            )
            if st.form_submit_button("Save Profile Changes", type="primary"):
                try:
                    updated = update_student_profile(fresh["id"], new_name, new_goal, new_diff)
                    st.session_state["user"] = updated
                    st.success("Profile updated successfully.")
                except AuthError as exc:
                    st.error(str(exc))

    with col2:
        st.subheader("Change Password")
        with st.form("change_pw_form"):
            cur_pw = st.text_input("Current Password", type="password")
            new_pw = st.text_input("New Password (min 6 chars)", type="password")
            conf_pw = st.text_input("Confirm New Password", type="password")
            if st.form_submit_button("Update Password"):
                if new_pw != conf_pw:
                    st.error("New passwords do not match.")
                else:
                    try:
                        change_password(fresh["id"], cur_pw, new_pw)
                        st.success("Password changed successfully.")
                    except AuthError as exc:
                        st.error(str(exc))


# ==============================================================================
# ADMIN / DEVELOPER PAGES (8 PAGES)
# ==============================================================================
def render_admin_student_stats() -> None:
    st.header("👥 Student Statistics (Aggregate Platform View)")
    data = get_admin_overview_stats()
    s = data["summary"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _kpi_card("Registered Students", str(s["total_students"]), "#2563EB")
    with c2:
        _kpi_card("Total Quiz Attempts", str(s["total_attempts"]), "#0D9488")
    with c3:
        _kpi_card("Platform Avg Score", f"{s['avg_quiz_score']:.1f}%", "#7C3AED")
    with c4:
        _kpi_card("RL Training Runs", str(s["total_training_runs"]), "#F59E0B")

    st.subheader("Student Cohort Progress")
    students = data["students"]
    if not students:
        st.info("No student accounts registered yet.")
    else:
        df = pd.DataFrame(students)
        df["avg_mastery_pct"] = (df["avg_mastery"] * 100.0).round(1)
        df["last_login_at"] = df["last_login_at"].fillna("Never")
        df = df[
            ["student_uid", "username", "full_name", "preferred_difficulty", "quizzes_taken", "avg_score", "avg_mastery_pct", "last_login_at"]
        ]
        df.columns = ["Student UID", "Username", "Name", "Preferred Diff", "Quizzes", "Avg Score (%)", "Avg Mastery (%)", "Last Login"]
        st.dataframe(df, width="stretch", hide_index=True)


def render_admin_question_bank() -> None:
    st.header("🗃️ Question Bank Overview & Management")
    overview = get_question_bank_overview()
    if overview:
        df_ov = pd.DataFrame(overview)
        pivot = df_ov.pivot_table(
            index=["subject_name", "topic_name"],
            columns="difficulty",
            values="question_count",
            fill_value=0,
            aggfunc="sum",
        ).reset_index()
        st.dataframe(pivot, width="stretch", hide_index=True)

    with st.expander("➕ Add New Question to Bank", expanded=False):
        subjects = list_subjects()
        subj_names = [s["name"] for s in subjects]
        # Subject selector stays outside st.form so Topic options update immediately on change
        q_subj = st.selectbox("Subject", subj_names, key="admin_add_q_subject")
        subj_id = next(s["id"] for s in subjects if s["name"] == q_subj)
        topics = list_topics(subject_id=subj_id)
        topic_names = [t["name"] for t in topics]
        with st.form("add_question_form"):
            q_topic = st.selectbox("Topic", topic_names)
            q_diff = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"])
            q_text = st.text_area("Question Text")
            opt1 = st.text_input("Option 1")
            opt2 = st.text_input("Option 2")
            opt3 = st.text_input("Option 3")
            opt4 = st.text_input("Option 4")
            correct_idx = st.selectbox("Correct Option", [1, 2, 3, 4])
            q_exp = st.text_area("Explanation")
            if st.form_submit_button("Add Question", type="primary"):
                opts = [opt1, opt2, opt3, opt4]
                try:
                    qid = add_question(
                        subject_name=q_subj,
                        topic_name=q_topic,
                        difficulty=q_diff,
                        question_text=q_text,
                        options=opts,
                        correct_answer=opts[correct_idx - 1],
                        explanation=q_exp,
                    )
                    st.success(f"Question #{qid} added to SQLite question bank.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    st.subheader("All Stored Questions")
    all_q = get_all_questions_list()
    if all_q:
        df_q = pd.DataFrame(all_q)
        subj_filter = st.selectbox("Filter Subject", ["All"] + sorted(df_q["subject_name"].unique().tolist()))
        if subj_filter != "All":
            df_q = df_q[df_q["subject_name"] == subj_filter]
        st.dataframe(df_q, width="stretch", hide_index=True)


def render_admin_training_controls() -> None:
    st.header("⚙️ RL Training Controls")
    st.warning(
        "Training experiments run on **synthetic simulated students** inside `LearningEnv`. "
        "Keep synthetic simulation metrics clearly distinct from real student outcomes."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Tabular Q-Learning")
        q_episodes = st.number_input("Q-Learning Episodes", min_value=100, max_value=20000, value=2000, step=250)
        q_seed = st.number_input("Q-Learning Seed", min_value=0, max_value=9999, value=42, step=1)
        if st.button("Train Q-Learning Agent", type="primary", width="stretch"):
            with st.spinner(f"Training Q-Learning for {q_episodes} episodes..."):
                _, summary = train_q_learning(episodes=int(q_episodes), seed=int(q_seed))
            st.success("Q-Learning training finished and model saved!")
            st.json(summary)

    with col2:
        st.subheader("Deep Q-Network (SB3 DQN)")
        dqn_steps = st.number_input("DQN Timesteps", min_value=1000, max_value=200000, value=25000, step=2500)
        dqn_seed = st.number_input("DQN Seed", min_value=0, max_value=9999, value=42, step=1)
        if st.button("Train DQN Agent", type="primary", width="stretch"):
            with st.spinner(f"Training DQN for {dqn_steps} timesteps..."):
                _, summary = train_dqn(total_timesteps=int(dqn_steps), seed=int(dqn_seed))
            st.success("DQN training finished and model saved!")
            st.json(summary)

    st.markdown("---")
    st.subheader("Full Multi-Seed Pipeline (Train Both + Evaluate vs Random Baseline)")
    if st.button("Run Full Training & Multi-Seed Evaluation", width="stretch"):
        with st.spinner("Training Q-Learning, training DQN, and evaluating across seeds (101, 202, 303)..."):
            res = train_and_compare_all(
                q_episodes=int(q_episodes),
                dqn_timesteps=int(dqn_steps),
                train_seed=int(q_seed),
            )
        st.success("Complete pipeline finished! Comparison results saved.")
        st.json(res["comparison"])


def _load_history_json(filename: str) -> dict[str, Any] | None:
    path = RESULTS_DIR / filename
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def render_admin_q_learning_results() -> None:
    st.header("📘 Q-Learning Results")
    runs = get_training_runs(algorithm="q_learning")
    history = _load_history_json("q_learning_history.json")

    if not runs and not history:
        st.info("No Q-Learning training runs recorded yet. Train the agent in **RL Training Controls**.")
        return

    if runs:
        df = pd.DataFrame(runs)[
            ["run_uid", "seed", "episodes_or_timesteps", "mean_reward", "std_reward", "mean_accuracy", "mean_mastery_gain", "training_time_seconds", "created_at"]
        ]
        df.columns = ["Run UID", "Seed", "Episodes", "Mean Reward (last 100)", "Std Reward", "Mean Accuracy", "Mean Mastery Gain", "Time (s)", "Timestamp"]
        st.dataframe(df, width="stretch", hide_index=True)

    if history:
        th = history.get("training_history", {})
        fig_r = plot_training_reward_curve(th.get("episode_rewards", []), "Q-Learning Episode Reward Curve", "#2563EB")
        if fig_r:
            st.plotly_chart(fig_r, width="stretch")
        fig_m = plot_training_metrics_curve(
            th.get("episode_accuracies", []),
            th.get("episode_mastery_gains", []),
            "Q-Learning Accuracy & Mastery Gain Over Episodes",
        )
        if fig_m:
            st.plotly_chart(fig_m, width="stretch")


def render_admin_dqn_results() -> None:
    st.header("🧠 DQN Results")
    runs = get_training_runs(algorithm="dqn")
    history = _load_history_json("dqn_history.json")

    if not runs and not history:
        st.info("No DQN training runs recorded yet. Train the agent in **RL Training Controls**.")
        return

    if runs:
        df = pd.DataFrame(runs)[
            ["run_uid", "seed", "episodes_or_timesteps", "mean_reward", "std_reward", "mean_accuracy", "mean_mastery_gain", "training_time_seconds", "created_at"]
        ]
        df.columns = ["Run UID", "Seed", "Timesteps", "Mean Reward (last 100)", "Std Reward", "Mean Accuracy", "Mean Mastery Gain", "Time (s)", "Timestamp"]
        st.dataframe(df, width="stretch", hide_index=True)

    if history:
        th = history.get("training_history", {})
        fig_r = plot_training_reward_curve(th.get("episode_rewards", []), "DQN Episode Reward Curve", "#0D9488")
        if fig_r:
            st.plotly_chart(fig_r, width="stretch")
        fig_m = plot_training_metrics_curve(
            th.get("episode_accuracies", []),
            th.get("episode_mastery_gains", []),
            "DQN Accuracy & Mastery Gain Over Episodes",
        )
        if fig_m:
            st.plotly_chart(fig_m, width="stretch")

    st.caption(f"TensorBoard logs directory: `{DEFAULT_TB_LOG_DIR}`")


def render_admin_comparison() -> None:
    st.header("⚖️ Algorithm Comparison (Q-Learning vs DQN vs Random Baseline)")
    st.info(
        "Controlled evaluation across identical synthetic student profiles "
        "(`balanced_beginner`, `math_struggler`, `ml_novice`, `advanced_learner`, `synthetic_random`) "
        "and multiple random seeds."
    )

    if st.button("Re-Run Controlled Evaluation Now", type="primary"):
        q_agent = QLearningAgent.load() if DEFAULT_Q_MODEL_PATH.exists() else None
        dqn_agent = DQNAgentWrapper.load() if DEFAULT_DQN_MODEL_PATH.exists() else None
        with st.spinner("Evaluating policies across seeds (101, 202, 303)..."):
            compare_algorithms(q_agent=q_agent, dqn_agent=dqn_agent)
        st.success("Evaluation updated.")

    if not DEFAULT_COMPARISON_PATH.exists():
        st.warning("No evaluation results found yet. Train models and run evaluation first.")
        return

    comp = json.loads(DEFAULT_COMPARISON_PATH.read_text(encoding="utf-8"))
    algos = comp.get("algorithms", {})
    if not algos:
        st.warning("Comparison file contains no algorithm metrics.")
        return

    rows = []
    for name, m in algos.items():
        rows.append(
            {
                "Algorithm": name,
                "Episodes": m["episodes_evaluated"],
                "Mean Reward": round(m["mean_reward"], 3),
                "Reward SD": round(m["std_reward"], 3),
                "Quiz Accuracy (%)": round(m["mean_accuracy"] * 100.0, 2),
                "Mastery Gain (%)": round(m["mean_mastery_gain"] * 100.0, 2),
                "ZPD Quality (%)": round(m["recommendation_quality"] * 100.0, 2),
                "Consistency (%)": round(m["learning_consistency"] * 100.0, 2),
                "Completion Rate (%)": round(m["mastery_completion_rate"] * 100.0, 2),
                "Training Time (s)": round(m["training_time_seconds"], 2),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    fig_r, fig_m = plot_algorithm_comparison(comp)
    if fig_r and fig_m:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(fig_r, width="stretch")
        with c2:
            st.plotly_chart(fig_m, width="stretch")

    with st.expander("Per-Profile Synthetic Breakdown", expanded=False):
        prof_rows = []
        for algo_name, metrics in algos.items():
            for prof_name, p_vals in metrics.get("per_profile", {}).items():
                prof_rows.append(
                    {
                        "Algorithm": algo_name,
                        "Synthetic Profile": prof_name,
                        "Mean Reward": round(p_vals["mean_reward"], 3),
                        "Quiz Accuracy (%)": round(p_vals["mean_accuracy"] * 100.0, 2),
                        "Mastery Gain (%)": round(p_vals["mean_mastery_gain"] * 100.0, 2),
                        "ZPD Quality (%)": round(p_vals["recommendation_quality"] * 100.0, 2),
                    }
                )
        if prof_rows:
            st.dataframe(pd.DataFrame(prof_rows), width="stretch", hide_index=True)


def render_admin_reward_graphs() -> None:
    st.header("📉 Training Reward Graphs & Recommendation Distribution")
    q_hist = _load_history_json("q_learning_history.json")
    dqn_hist = _load_history_json("dqn_history.json")
    q_rewards = q_hist["training_history"]["episode_rewards"] if q_hist else None
    dqn_rewards = dqn_hist["training_history"]["episode_rewards"] if dqn_hist else None

    c1, c2 = st.columns(2)
    with c1:
        fig_q = plot_training_reward_curve(q_rewards or [], "Q-Learning Reward Curve", "#2563EB")
        if fig_q:
            st.plotly_chart(fig_q, width="stretch")
        else:
            st.info("No Q-Learning training history available.")
    with c2:
        fig_d = plot_training_reward_curve(dqn_rewards or [], "DQN Reward Curve", "#0D9488")
        if fig_d:
            st.plotly_chart(fig_d, width="stretch")
        else:
            st.info("No DQN training history available.")

    st.subheader("Matplotlib Side-by-Side Reward Diagnostic")
    mpl_fig = create_matplotlib_reward_chart(q_rewards, dqn_rewards)
    if mpl_fig:
        st.pyplot(mpl_fig)
    else:
        st.info("Train at least one RL model to render the Matplotlib comparison figure.")

    st.subheader("Live Platform Recommendation Distribution")
    dist = get_recommendation_distribution()
    fig_dist = plot_recommendation_distribution(dist)
    if fig_dist:
        st.plotly_chart(fig_dist, width="stretch")
    else:
        st.info("No student recommendations logged yet.")


def render_admin_model_management() -> None:
    st.header("💾 Model Management & Environment Verification")
    models = [
        ("Tabular Q-Learning Model", DEFAULT_Q_MODEL_PATH),
        ("Deep Q-Network (SB3 DQN) Model", DEFAULT_DQN_MODEL_PATH),
    ]

    for label, path in models:
        exists = path.exists()
        size_kb = (path.stat().st_size / 1024.0) if exists else 0.0
        st.markdown(
            f"""
            <div class="al-card">
                <h4>{_e(label)}</h4>
                <p><strong>Path:</strong> <code>{_e(path)}</code></p>
                <p><strong>Status:</strong> {'✅ Available' if exists else '⚠️ Not trained yet'} · <strong>Size:</strong> {size_kb:.1f} KB</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Verify Saved Model Loading", width="stretch"):
            msgs = []
            if DEFAULT_Q_MODEL_PATH.exists():
                qa = QLearningAgent.load()
                msgs.append(f"Q-Learning loaded ({len(qa.q_table)} discretized states).")
            else:
                msgs.append("Q-Learning model missing.")
            if DEFAULT_DQN_MODEL_PATH.exists():
                da = DQNAgentWrapper.load()
                msgs.append("DQN model loaded successfully.")
            else:
                msgs.append("DQN model missing.")
            st.info(" | ".join(msgs))

    with c2:
        if st.button("Run Gymnasium & SB3 Environment Checks", width="stretch"):
            try:
                env = LearningEnv()
                gym_check_env(env, skip_render_check=True)
                sb3_check_env(env, warn=True)
                st.success("Both Gymnasium check_env and Stable-Baselines3 check_env passed!")
            except Exception as exc:
                st.error(f"Environment check failed: {exc}")


# ==============================================================================
# MAIN APPLICATION ROUTER
# ==============================================================================
def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    initialize_database()
    _init_session_state()

    user = st.session_state.get("user")
    if not user:
        render_auth_page()
        return

    with st.sidebar:
        st.markdown("### 🎓 AdaptiveLearn AI")
        st.caption(f"Signed in as **{user['full_name']}** (`{user['role']}`)")
        st.markdown("---")

        if user["role"] == "student":
            student_pages = [
                "Home Dashboard",
                "Subject Selection",
                "Topic Selection",
                "Interactive Quiz",
                "Quiz Results",
                "AI Recommendations",
                "Learning Progress",
                "Learning History",
                "Student Profile",
            ]
            current_idx = (
                student_pages.index(st.session_state["student_page"])
                if st.session_state["student_page"] in student_pages
                else 0
            )
            chosen = st.radio("Student Navigation", student_pages, index=current_idx)
            st.session_state["student_page"] = chosen
        else:
            admin_pages = [
                "Student Statistics",
                "Question Bank Overview",
                "RL Training Controls",
                "Q-Learning Results",
                "DQN Results",
                "Algorithm Comparison",
                "Training Reward Graphs",
                "Model Management",
            ]
            current_idx = (
                admin_pages.index(st.session_state["admin_page"])
                if st.session_state["admin_page"] in admin_pages
                else 0
            )
            chosen = st.radio("Developer Navigation", admin_pages, index=current_idx)
            st.session_state["admin_page"] = chosen

        st.markdown("---")
        if st.button("🚪 Sign Out", width="stretch"):
            _logout()

    if user["role"] == "student":
        page = st.session_state["student_page"]
        if page == "Home Dashboard":
            render_student_home(user)
        elif page == "Subject Selection":
            render_subject_selection(user)
        elif page == "Topic Selection":
            render_topic_selection(user)
        elif page == "Interactive Quiz":
            render_interactive_quiz(user)
        elif page == "Quiz Results":
            render_quiz_results(user)
        elif page == "AI Recommendations":
            render_ai_recommendations(user)
        elif page == "Learning Progress":
            render_learning_progress(user)
        elif page == "Learning History":
            render_learning_history(user)
        elif page == "Student Profile":
            render_student_profile(user)
    else:
        page = st.session_state["admin_page"]
        if page == "Student Statistics":
            render_admin_student_stats()
        elif page == "Question Bank Overview":
            render_admin_question_bank()
        elif page == "RL Training Controls":
            render_admin_training_controls()
        elif page == "Q-Learning Results":
            render_admin_q_learning_results()
        elif page == "DQN Results":
            render_admin_dqn_results()
        elif page == "Algorithm Comparison":
            render_admin_comparison()
        elif page == "Training Reward Graphs":
            render_admin_reward_graphs()
        elif page == "Model Management":
            render_admin_model_management()


if __name__ == "__main__":
    main()
