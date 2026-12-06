# AdaptiveLearn AI

**Personalized Multi-Subject Learning System Using Reinforcement Learning (Q-Learning & Deep Q-Network)**

---

## 1. Project Introduction

**AdaptiveLearn AI** is an end-to-end, AI-powered adaptive learning web platform built with Python, Streamlit, SQLite, Gymnasium, Stable-Baselines3, PyTorch, and Plotly. It pairs an interactive multi-subject quiz platform with two Reinforcement Learning (RL) recommendation engines—**Tabular Q-Learning** and **Deep Q-Network (DQN)**—that learn how to select the optimal next subject and difficulty level for each student based on their mastery, recent quiz accuracy, difficulty history, and learning progress.

---

## 2. Objectives

- Support multiple independent student accounts with secure authentication and isolated progress histories.
- Deliver interactive quizzes across four academic subjects (`Python Programming`, `Mathematics`, `Machine Learning`, and `Computer Science`) at three difficulty tiers (`Easy`, `Medium`, `Hard`).
- Operate the quiz system independently of the RL recommendation engine so quizzes, scoring, explanations, and persistence always function reliably.
- Model adaptive tutoring as a Gymnasium reinforcement learning environment with a shared Zone-of-Proximal-Development (ZPD) reward function.
- Train, save, load, and compare **Tabular Q-Learning**, **DQN**, and a **Random Baseline** under controlled synthetic student profiles and multiple random seeds.
- Provide separate, role-scoped **Student Portal** and **Developer / Admin Console** dashboards with real, data-driven Plotly and Matplotlib visualizations.

---

## 3. Features

- **Multi-Student Authentication & Privacy**:
  - Unique `STU-*` student IDs, PBKDF2-HMAC-SHA256 password hashing with random per-user 16-byte salts (no plaintext passwords ever stored).
  - Strict student-level data isolation across profiles, quiz history, topic progress, and recommendations.
- **Multi-Subject Question Bank & Interactive Quiz Engine**:
  - 64 curated questions across 4 subjects and 16 topics, expandable via the Admin Question Bank UI or `data.database.add_question()`.
  - Smart question selection prioritizes unseen questions before repeating past items.
  - Real-time timer, instant grading, per-question feedback with explanations, and SQLite persistence.
- **Reinforcement Learning Recommendation Engine**:
  - Custom 10-feature continuous state space and 12 discrete `(subject, difficulty)` actions.
  - Shared reward function optimizing mastery growth and challenge fit while penalizing consistently too-easy or too-hard recommendations.
  - Post-quiz recommendation generation with human-readable explanations and side-by-side Q-Learning vs. DQN policy comparison.
- **Role-Separated Streamlit Dashboards**:
  - **10 Student Views**: Auth/Registration, Home Dashboard, Subject Selection, Topic Selection, Interactive Quiz, Quiz Results, AI Recommendations, Learning Progress, Learning History, Student Profile.
  - **8 Developer/Admin Views**: Student Statistics, Question Bank Overview, RL Training Controls, Q-Learning Results, DQN Results, Algorithm Comparison, Training Reward Graphs, Model Management.

---

## 4. Technologies

- **Python**: 3.12 (compatible with 3.11+)
- **Web Application**: Streamlit
- **Database**: SQLite3 with foreign keys, indexes, transactions, and parameterized queries
- **Data Processing**: NumPy, Pandas
- **Reinforcement Learning**: Gymnasium, Stable-Baselines3, PyTorch, TensorBoard
- **Visualizations**: Plotly, Matplotlib
- **Testing**: Pytest

---

## 5. Project Architecture

```text
ADAPTIVELEARN/
├── app.py                      # Main Streamlit application (Student + Developer/Admin portals)
├── requirements.txt            # Python package dependencies
├── README.md                   # Documentation
├── .gitignore                  # Git ignore rules
├── data/
│   ├── __init__.py
│   ├── database.py             # SQLite schema, transactions, initialization & seeding
│   ├── questions.json          # Initial 64-question multi-subject bank
│   └── adaptivelearn.db        # Auto-created SQLite database (gitignored)
├── environment/
│   ├── __init__.py
│   ├── learning_env.py         # Custom Gymnasium environment (10-D state, 12 discrete actions)
│   └── reward.py               # Shared ZPD + mastery-gain reward function
├── agents/
│   ├── __init__.py
│   ├── q_learning.py           # Tabular Q-Learning with state discretization & epsilon-greedy
│   ├── dqn_agent.py            # Stable-Baselines3 DQN (MlpPolicy [128, 128], TensorBoard)
│   ├── train.py                # CLI & programmatic training pipeline
│   └── evaluate.py             # Multi-seed evaluation vs. Random Baseline
├── services/
│   ├── __init__.py
│   ├── authentication.py       # Registration, PBKDF2 hashing, login, profile isolation
│   ├── quiz_service.py         # Question selection, grading, mastery updates, history
│   ├── recommendation.py       # Observation builder & RL recommendation service
│   └── analytics.py            # Student-scoped and admin aggregate SQLite queries
├── dashboard/
│   ├── __init__.py
│   └── analytics.py            # Plotly & Matplotlib charts
├── models/                     # Saved Q-Learning (.pkl), DQN (.zip), and TensorBoard logs
├── results/                    # Saved training histories and evaluation comparison JSON
└── tests/
    ├── __init__.py
    ├── test_authentication.py
    ├── test_environment.py
    ├── test_agents.py
    └── test_quiz.py
```

---

## 6. Installation & Environment Setup (Windows PowerShell)

1. Open Windows PowerShell in the project root directory:
   ```powershell
   cd "c:\Users\praveen k r\OneDrive\Desktop\ADAPTIVELEARN"
   ```

2. (Optional) Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install required packages:
   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Initialize the SQLite database (also happens automatically on first run):
   ```powershell
   python -c "from data.database import initialize_database; print(initialize_database())"
   ```

---

## 7. Execution Commands (Windows PowerShell)

### Run Automated Tests
```powershell
python -m pytest tests/ -v
```

### Train & Evaluate Both RL Agents (Q-Learning + DQN + Random Baseline)
```powershell
python -m agents.train
```

Custom training options:
```powershell
python -m agents.train --algo q_learning --episodes 3000 --seed 42
python -m agents.train --algo dqn --timesteps 30000 --seed 42
python -m agents.train --algo evaluate
```

### Launch TensorBoard (optional, to inspect DQN training logs)
```powershell
tensorboard --logdir models/tensorboard
```

### Launch the Streamlit Web Application
```powershell
# Optional: set an admin setup key before launching if creating additional admin accounts
$env:ADAPTIVELEARN_ADMIN_KEY = "your-secret-setup-key"
streamlit run app.py
```

---

## 8. Database Design

`data/database.py` initializes eight normalized SQLite tables with `PRAGMA foreign_keys = ON` and parameterized SQL queries:

| Table | Purpose |
| :--- | :--- |
| `students` | Student & admin accounts, `student_uid`, PBKDF2 password hashes, goals |
| `subjects` | Academic subjects (`Python Programming`, `Mathematics`, `Machine Learning`, `Computer Science`) |
| `topics` | Topics linked to subjects via `subject_id` |
| `questions` | Multiple-choice questions, JSON options, correct answer, difficulty, explanation |
| `quiz_attempts` | Per-quiz scores, time spent, timestamps, and per-question answer breakdown JSON |
| `student_progress` | Per-student, per-topic mastery (`0.0–1.0`), attempts, and accuracy |
| `recommendations` | Logged RL recommendations, action IDs, confidence scores, reasons, state snapshots |
| `training_runs` | Recorded RL training runs, hyperparameters, rewards, and evaluation metrics |

---

## 9. Reinforcement Learning Formulation

### Environment (`environment/learning_env.py`)
- **State (`Box(0.0, 1.0, shape=(10,), float32)`)**:
  - Indices `0–3`: Subject mastery scores (`Python`, `Mathematics`, `Machine Learning`, `Computer Science`)
  - Index `4`: Recent quiz accuracy
  - Index `5`: Previous learning performance (rolling EMA)
  - Index `6`: Difficulty history (rolling average of recent difficulties)
  - Index `7`: Last recommended difficulty (`0.0` Easy, `0.5` Medium, `1.0` Hard)
  - Index `8`: Overall learning progress toward target mastery (`0.85`)
  - Index `9`: Challenge balance indicator (`0.5` = balanced Zone of Proximal Development)
- **Action (`Discrete(12)`)**: 4 subjects × 3 difficulty levels (`Easy`, `Medium`, `Hard`).
- **Reward (`environment/reward.py`)**:
  - Primary driver: `15.0 * (mastery_after - mastery_before)` so quiz accuracy alone on already-mastered material is never rewarded.
  - Zone of Proximal Development (ZPD) bonus when difficulty matches student mastery and quiz succeeds.
  - Balanced-subject bonus when focusing on lagging subjects.
  - Escalating penalties when recommendations are repeatedly too easy or too hard.
  - Completion bonus when all 4 subjects reach target mastery (`0.85`).

### Tabular Q-Learning (`agents/q_learning.py`)
- Discretizes the 4 subject masteries into 4 proficiency bands (`<0.30`, `<0.55`, `<0.78`, `>=0.78`), recent accuracy into 3 bands, and challenge balance into 3 bands (`2,304` compact states × `12` actions).
- Uses epsilon-greedy exploration with multiplicative decay (`epsilon=1.0 -> 0.05`), learning rate `alpha=0.12`, discount factor `gamma=0.95`.
- Supports deterministic policy evaluation (`explore=False`) and `.pkl` persistence.

### Deep Q-Network (`agents/dqn_agent.py`)
- Built with `stable_baselines3.DQN` (`MlpPolicy`) and a PyTorch two-hidden-layer MLP (`[128, 128]`).
- Uses experience replay (`buffer_size=20,000`), periodic target network updates (`target_update_interval=250`), epsilon exploration schedule, TensorBoard logging, and `.zip` model persistence.

---

## 10. Algorithm Comparison Methodology

Evaluation (`agents/evaluate.py`) runs **held-out episodes** across **multiple random seeds** (`101`, `202`, `303`) and **identical synthetic student profiles** (`balanced_beginner`, `math_struggler`, `ml_novice`, `advanced_learner`, and `synthetic_random`) for:
1. **Random Baseline**
2. **Tabular Q-Learning**
3. **Deep Q-Network (DQN)**

Reported metrics include **Mean Episode Reward ± SD**, **Quiz Accuracy**, **Mastery Gain**, **Recommendation Quality (ZPD Match Rate)**, **Learning Consistency**, **Completion Rate**, and **Training Time**. Synthetic simulation experiments are explicitly separated from real student quiz outcomes stored in SQLite.
