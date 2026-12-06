# AdaptiveLearn AI — Senior Project Audit Report

**Audit Date:** December 6, 2026  
**Scope:** End-to-end review of architecture, authentication & security, SQLite persistence, quiz system, Reinforcement Learning (Q-Learning & DQN), personalized recommendation engine, algorithm comparison, Streamlit dashboards, automated tests, and documentation.

---

## 1. Executive Summary

AdaptiveLearn AI is a functional, modular Python/Streamlit/SQLite/RL platform with real end-to-end integration between student quiz performance and RL-driven recommendations. All **12** audit areas were inspected and exercised against both empty and populated states.

During the audit, **8 concrete defects / gaps** (including 1 high-severity authorization issue, 1 HTML rendering/XSS bug affecting Python `<class 'float'>` answers, 1 Streamlit form state bug, 1 DQN training telemetry approximation bug, 1 RL state-alignment mismatch, 1 admin cohort query leak, 1 quiz submission duplicate/cross-topic guard gap, and missing UI breakdowns) were identified, fixed, and verified with **17 passing pytest cases**, populated `AppTest` rendering across all views, and a live Streamlit server health check.

---

## 2. Completed Features Verified

1. **Multi-Student Authentication & Data Isolation (`services/authentication.py`)**:
   - Unique `STU-*` student UIDs, PBKDF2-HMAC-SHA256 password hashing (200,000 iterations + 16-byte random salt), username/email login, duplicate account rejection, profile editing, password change, and cross-student isolation (`get_student_profile` blocks mismatched `requesting_student_id`).
2. **SQLite Database & Persistence (`data/database.py`, `data/questions.json`)**:
   - Auto-initializes 8 normalized tables (`students`, `subjects`, `topics`, `questions`, `quiz_attempts`, `student_progress`, `recommendations`, `training_runs`) with `PRAGMA foreign_keys = ON`, indexes, transactions, and parameterized SQL.
   - Pre-seeded with **64 questions** (16 per subject across 4 topics per subject and `Easy`/`Medium`/`Hard` difficulties). Existing student account (`STU-F57030B8A6` / `rocky_77`) verified intact.
3. **Quiz System (`services/quiz_service.py`)**:
   - Functions completely independently of RL models. Prioritizes unseen questions per student/topic, grades answers server-side against SQLite, records time spent, saves detailed per-question feedback & explanations, and updates topic mastery in `student_progress`.
4. **Reinforcement Learning Environment & Shared Reward (`environment/learning_env.py`, `environment/reward.py`)**:
   - `LearningEnv` implements `Box(0.0, 1.0, (10,), float32)` continuous observations and `Discrete(12)` actions (4 subjects × 3 difficulties), proper termination (`all masteries >= 0.85`) and truncation (`max_steps = 30`).
   - Passes both `gymnasium.utils.env_checker.check_env` and `stable_baselines3.common.env_checker.check_env`.
   - Both Q-Learning and DQN share the exact same 10-D observation definition, 12-action mapping, and Zone-of-Proximal-Development (ZPD) + mastery-gain reward function (`compute_learning_reward`).
5. **Q-Learning & DQN Agents (`agents/q_learning.py`, `agents/dqn_agent.py`, `agents/train.py`)**:
   - Tabular Q-Learning discretizes the 10-D state into 2,304 states (`4^4 × 3 × 3`), implements epsilon-greedy exploration with decay, TD updates, deterministic evaluation, and `.pkl` save/load.
   - DQN uses Stable-Baselines3 `MlpPolicy` with `[128, 128]` hidden layers, experience replay, target network updates, TensorBoard logging, reproducible seeds, and `.zip` + `.meta.json` save/load.
6. **Recommendation Engine Connected to Real Student Performance (`services/recommendation.py`)**:
   - `build_student_observation()` reads the logged-in student's real `student_progress` and `quiz_attempts` from SQLite, constructs the 10-D observation vector, queries Q-Learning or DQN, selects the lowest-mastery topic in the recommended subject, explains the decision, and persists the recommendation in `recommendations`.
7. **Controlled Algorithm Comparison (`agents/evaluate.py`)**:
   - Compares `RandomPolicy`, `QLearningAgent`, and `DQNAgentWrapper` across identical synthetic student profiles (`balanced_beginner`, `math_struggler`, `ml_novice`, `advanced_learner`, `synthetic_random`) and multiple random seeds (`101, 202, 303`).
8. **Role-Separated Streamlit Dashboards & Charts (`app.py`, `dashboard/analytics.py`)**:
   - All 10 Student views and 8 Developer/Admin views render cleanly with Plotly and Matplotlib visualizations and informative empty states.
9. **Documentation (`README.md`)**:
   - Covers installation, PowerShell execution commands, database schema, RL formulation, and comparison methodology.

---

## 3. Incomplete Features & Remaining Gaps Found

1. **Q-Value Explanation Visualization Was Missing in UI**:
   - `generate_recommendation()` already returned `q_values` across all 12 actions, but `render_ai_recommendations()` did not plot them. *(Fixed during audit via `plot_action_q_values`.)*
2. **Per-Profile Synthetic Breakdown Was Hidden in UI**:
   - `evaluate.py` computed and saved `per_profile` metrics in `results/comparison_results.json`, but `render_admin_comparison()` only showed aggregate metrics. *(Fixed during audit with an expandable per-profile table.)*
3. **Quiz Results Direct-View Recommendation Lookup**:
   - Visiting `Quiz Results` in a fresh session loaded the last quiz attempt from SQLite, but did not display the saved recommendation if `last_recommendation` wasn't in `session_state`. *(Fixed during audit.)*
4. **No Automated Browser E2E (Playwright/Selenium) Suite**:
   - UI rendering is verified with Streamlit `AppTest` and live server HTTP health probing, not full browser DOM click-through tests.
5. **Single-Seed Default Training CLI**:
   - `agents/train.py` evaluates across multiple seeds (`101, 202, 303`), while default training uses one training seed (`--seed 42`) unless invoked repeatedly with different `--seed` values.

---

## 4. Errors & Bugs Discovered

| # | Severity | Area | Issue Found |
| :- | :--- | :--- | :--- |
| 1 | **High (Security)** | `app.py`, `services/authentication.py` | Open Admin Self-Registration: any user on the login screen could register an `admin` account with no verification and view `Student Statistics` (other students' UIDs, usernames, full names, quiz counts, scores, and last login timestamps). |
| 2 | **Medium (Bug + XSS)** | `app.py` | Unescaped HTML in `st.markdown(..., unsafe_allow_html=True)`: options containing angle brackets such as Python's `"<class 'float'>"` were parsed as blank HTML tags in `Quiz Results`, and user-controlled fields (`full_name`, `learning_goal`) were not HTML-escaped. |
| 3 | **Medium (UI Bug)** | `app.py` | In `render_admin_question_bank()`, the `Subject` selectbox was inside `st.form("add_question_form")`, preventing the `Topic` selectbox from updating when changing subjects prior to form submission. |
| 4 | **Medium (RL Telemetry)** | `agents/dqn_agent.py`, `environment/learning_env.py` | `EpisodeMetricsCallback._on_step` attempted to approximate starting mastery from `self.locals.get("obs_tensor")` with a hardcoded `0.35` fallback, causing inaccurate `mean_mastery_gain` logging during DQN training. |
| 5 | **Medium (RL Alignment)** | `services/recommendation.py` | `build_student_observation()` had minor state-representation drift from `LearningEnv`: empty-history defaults used `avg_diff_history=0.0` / `last_diff_norm=0.0` instead of `0.5` / mastery-tiered initial values, and `challenge_balance` only inspected the single latest quiz instead of a trajectory with `assess_difficulty_fit()`. |
| 6 | **Low (Data Hygiene)** | `services/analytics.py`, `app.py` | `get_admin_overview_stats()` included `role = 'admin'` rows inside the "Student Cohort Progress" table and displayed raw `None` for `last_login_at`. |
| 7 | **Low (Integrity)** | `services/quiz_service.py` | `submit_quiz_attempt()` did not reject duplicate `question_id` entries in `submitted_answers` or cross-topic question ID mismatches. |
| 8 | **Low (Deprecation)** | `app.py` | 34 `use_container_width=True` calls triggered Streamlit 1.68 deprecation warnings (`width="stretch"`). |

---

## 5. Corrections Made During Audit

1. **Admin Registration Hardening** ([authentication.py](file:///c:/Users/praveen%20k%20r/OneDrive/Desktop/ADAPTIVELEARN/services/authentication.py), [app.py](file:///c:/Users/praveen%20k%20r/OneDrive/Desktop/ADAPTIVELEARN/app.py), [README.md](file:///c:/Users/praveen%20k%20r/OneDrive/Desktop/ADAPTIVELEARN/README.md)):
   - Added `has_admin_account()` and `register_admin_account()`. Allows bootstrapping only the first admin when none exists (if `ADAPTIVELEARN_ADMIN_KEY` is unset); any subsequent admin creation requires `ADAPTIVELEARN_ADMIN_KEY` verified via `hmac.compare_digest`.
2. **HTML Escaping Across All Custom Cards** ([app.py](file:///c:/Users/praveen%20k%20r/OneDrive/Desktop/ADAPTIVELEARN/app.py)):
   - Added `_e()` (`html.escape`) and applied it to all dynamic values inside `unsafe_allow_html=True` blocks so `<class 'float'>` and special characters render literally and safely.
3. **Dynamic Subject/Topic Form Fix** ([app.py](file:///c:/Users/praveen%20k%20r/OneDrive/Desktop/ADAPTIVELEARN/app.py)):
   - Moved `q_subj = st.selectbox("Subject", ...)` outside `st.form("add_question_form")` so `Topic` options update immediately when the subject changes.
4. **Exact DQN Episode Mastery Gain Telemetry** ([learning_env.py](file:///c:/Users/praveen%20k%20r/OneDrive/Desktop/ADAPTIVELEARN/environment/learning_env.py), [dqn_agent.py](file:///c:/Users/praveen%20k%20r/OneDrive/Desktop/ADAPTIVELEARN/agents/dqn_agent.py)):
   - Added `"initial_mean_mastery"` to `LearningEnv.step()`'s `info` dict and updated `EpisodeMetricsCallback` to use it directly.
5. **Observation Vector Alignment** ([recommendation.py](file:///c:/Users/praveen%20k%20r/OneDrive/Desktop/ADAPTIVELEARN/services/recommendation.py)):
   - Aligned `build_student_observation()` with `LearningEnv._get_obs()` for both zero-attempt initializations and chronological EMA + `assess_difficulty_fit()` challenge-balance calculation.
6. **Admin Cohort Filtering & Quiz Guards** ([analytics.py](file:///c:/Users/praveen%20k%20r/OneDrive/Desktop/ADAPTIVELEARN/services/analytics.py), [quiz_service.py](file:///c:/Users/praveen%20k%20r/OneDrive/Desktop/ADAPTIVELEARN/services/quiz_service.py)):
   - Added `WHERE st.role = 'student'` in `get_admin_overview_stats()`, formatted empty `last_login_at` as `"Never"`, and rejected duplicate `question_id` or subject/topic mismatches in `submit_quiz_attempt()`.
7. **UI Enhancements & Deprecation Cleanup** ([dashboard/analytics.py](file:///c:/Users/praveen%20k%20r/OneDrive/Desktop/ADAPTIVELEARN/dashboard/analytics.py), [app.py](file:///c:/Users/praveen%20k%20r/OneDrive/Desktop/ADAPTIVELEARN/app.py)):
   - Added `plot_action_q_values()` chart on `AI Recommendations`, added `Per-Profile Synthetic Breakdown` table on `Algorithm Comparison`, loaded saved recommendation on `Quiz Results`, and migrated `use_container_width=True` to `width="stretch"`.
8. **Expanded Automated Tests** ([tests/test_authentication.py](file:///c:/Users/praveen%20k%20r/OneDrive/Desktop/ADAPTIVELEARN/tests/test_authentication.py), [tests/test_quiz.py](file:///c:/Users/praveen%20k%20r/OneDrive/Desktop/ADAPTIVELEARN/tests/test_quiz.py), [tests/test_agents.py](file:///c:/Users/praveen%20k%20r/OneDrive/Desktop/ADAPTIVELEARN/tests/test_agents.py)):
   - Added `test_admin_registration_protection`, `test_quiz_submission_rejects_duplicates_and_wrong_topic`, and `test_student_observation_connects_quiz_performance`.

---

## 6. Test Results (Observed After Final Edits)

- **Automated Test Suite (`python -m pytest tests/ -v`)**:
  - **17 passed, 0 failed** in **27.62s** (1 external warning from `anyio` pytest plugin).
  - Covers: registration, PBKDF2 hashing, login, duplicate rejection, cross-student isolation, persistence, admin setup-key protection, Gymnasium & SB3 `check_env`, observation/action bounds, reward shaping, truncation/termination, Q-Learning TD updates/save/load, DQN `[128, 128]` init/train/save/load, student observation connection to quiz attempts, recommendation generation & comparison, question bank seeding/extension, duplicate/wrong-topic quiz guards, and unseen-question prioritization.
- **Populated UI Audit (`streamlit.testing.v1.AppTest`, isolated temporary DB)**:
  - Passed across all authenticated Student and Developer/Admin pages with zero exceptions and zero `use_container_width` deprecation warnings.
- **Live Server Check**:
  - `python -m streamlit run app.py --server.headless true` verified healthy (`/_stcore/health` -> `ok`).

---

## 7. Training & Controlled Evaluation Results (Synthetic Student Experiments)

Results recorded from the initial training & 75-episode controlled evaluation run (`python -m agents.train --episodes 2500 --timesteps 25000 --seed 42`; saved in `results/comparison_results.json`):

| Algorithm | Training Budget & Time | Mean Reward ± SD | Quiz Accuracy | Mastery Gain | ZPD Quality | Consistency (Gain ≥ 25%) | Completion Rate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Random Baseline** | N/A (`0.00s`) | `15.17 ± 9.33` | `57.44%` | `+33.05%` | `50.14%` | `88.00%` | `17.33%` |
| **Tabular Q-Learning** | 2,500 episodes (`44.63s`) | `34.06 ± 8.45` | `67.23%` | `+44.93%` | `90.59%` | `97.33%` | `20.00%` |
| **DQN (`MlpPolicy [128, 128]`)** | 25,000 timesteps (`61.16s`) | `41.96 ± 10.61` | `68.77%` | `+53.29%` | `94.42%` | `97.33%` | `46.67%` |

*(Note: `results/dqn_history.json` reflects the pre-fix callback telemetry from that initial training run; re-running `python -m agents.train --algo dqn` will populate `dqn_history.json` using the exact `initial_mean_mastery` info field.)*

---

## 8. Remaining Limitations

1. **Python 3.12 Runtime**: The host environment runs Python `3.12.3` rather than Python `3.11`; all dependencies are installed and passing on `3.12.3`.
2. **Synthetic Simulation vs. Real Student Longitudinal Data**: Trained RL policies are learned in `LearningEnv` using an IRT-inspired synthetic student simulator. Real student quiz attempts update `student_progress` and feed the live state vector, but do not yet perform online fine-tuning of the RL weights from real student trajectories.
3. **Topic-Level Selection Uses Heuristic Ordering**: The RL action selects `(Subject, Difficulty)` (12 actions), while the specific topic within that subject is chosen deterministically by lowest mastery / fewest attempts (`_select_best_topic_for_subject`).
4. **Question Bank Size per (Topic, Difficulty)**: With 64 initial questions (4 per topic across 3 difficulties), selecting 4 questions at a single fixed difficulty draws fallback questions from other difficulties within the same topic.

---

## 9. Recommendations Before Internship Submission

1. **Re-run DQN training once** (`python -m agents.train`) so `results/dqn_history.json` uses the updated exact `initial_mean_mastery` callback logging, and verify `results/comparison_results.json` updates cleanly.
2. **Set `ADAPTIVELEARN_ADMIN_KEY`** before any shared/demo deployment if you plan to create more than one administrator account.
3. **Expand the question bank** via the Developer Console's **Question Bank Overview → Add New Question** form (or `data/questions.json`) to at least 3–4 questions per `(topic, difficulty)` cell so single-difficulty quizzes rarely need mixed-difficulty fallback.
4. **Demonstrate clearly in your presentation** the separation between **synthetic RL evaluation** (`Algorithm Comparison` tab) and **real student learning outcomes** (`Learning Progress` / `Home Dashboard`).
