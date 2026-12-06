"""Plotly and Matplotlib visualization builders for AdaptiveLearn AI."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PALETTE = {
    "primary": "#2563EB",
    "secondary": "#0D9488",
    "accent": "#F59E0B",
    "danger": "#DC2626",
    "purple": "#7C3AED",
    "slate": "#475569",
}


def _apply_clean_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title={"text": title, "font": {"size": 16, "color": "#0F172A"}},
        template="plotly_white",
        height=height,
        margin={"l": 45, "r": 25, "t": 55, "b": 45},
        font={"family": "Inter, Segoe UI, sans-serif", "color": "#1E293B"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    return fig


def plot_subject_mastery_bar(subject_rows: list[dict[str, Any]]) -> go.Figure | None:
    """Create a Plotly bar chart of student mastery across subjects."""
    if not subject_rows:
        return None
    df = pd.DataFrame(subject_rows)
    df["mastery_pct"] = (df["avg_mastery"] * 100.0).round(1)
    fig = px.bar(
        df,
        x="subject_name",
        y="mastery_pct",
        color="subject_name",
        text="mastery_pct",
        color_discrete_sequence=[PALETTE["primary"], PALETTE["secondary"], PALETTE["purple"], PALETTE["accent"]],
        labels={"subject_name": "Subject", "mastery_pct": "Mastery (%)"},
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", showlegend=False)
    fig.update_yaxes(range=[0, 108])
    return _apply_clean_layout(fig, "Subject Mastery Overview (%)")


def plot_quiz_accuracy_trend(attempts: list[dict[str, Any]]) -> go.Figure | None:
    """Create a Plotly line chart of quiz accuracy over chronological attempts."""
    if not attempts:
        return None
    df = pd.DataFrame(attempts).sort_values(["completed_at", "id"])
    df["attempt_num"] = range(1, len(df) + 1)
    fig = px.line(
        df,
        x="attempt_num",
        y="score_pct",
        color="subject_name",
        markers=True,
        hover_data=["topic_name", "difficulty", "completed_at"],
        labels={"attempt_num": "Quiz Attempt #", "score_pct": "Score (%)", "subject_name": "Subject"},
    )
    fig.update_yaxes(range=[0, 105])
    return _apply_clean_layout(fig, "Quiz Accuracy Trend Over Attempts")


def plot_topic_performance(topic_rows: list[dict[str, Any]]) -> go.Figure | None:
    """Create a horizontal Plotly bar chart of topic-level mastery."""
    if not topic_rows:
        return None
    df = pd.DataFrame(topic_rows)
    df["mastery_pct"] = (df["mastery_score"] * 100.0).round(1)
    df = df.sort_values("mastery_pct", ascending=True)
    fig = px.bar(
        df,
        x="mastery_pct",
        y="topic_name",
        color="subject_name",
        orientation="h",
        text="mastery_pct",
        hover_data=["attempts_count", "last_difficulty"],
        labels={"mastery_pct": "Mastery (%)", "topic_name": "Topic", "subject_name": "Subject"},
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_xaxes(range=[0, 110])
    return _apply_clean_layout(fig, "Topic-Level Mastery Breakdown", height=520)


def plot_student_progress_over_time(attempts: list[dict[str, Any]]) -> go.Figure | None:
    """Create a cumulative accuracy & questions mastered chart over time."""
    if not attempts:
        return None
    df = pd.DataFrame(attempts).sort_values(["completed_at", "id"]).copy()
    df["step"] = range(1, len(df) + 1)
    df["cumulative_avg_score"] = df["score_pct"].expanding().mean().round(2)
    df["cumulative_correct"] = df["correct_answers"].cumsum()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["step"],
            y=df["score_pct"],
            mode="markers+lines",
            name="Quiz Score (%)",
            line={"color": "#94A3B8", "dash": "dot"},
            marker={"size": 8, "color": PALETTE["primary"]},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["step"],
            y=df["cumulative_avg_score"],
            mode="lines",
            name="Running Average (%)",
            line={"color": PALETTE["secondary"], "width": 3},
        )
    )
    fig.update_xaxes(title_text="Completed Quizzes")
    fig.update_yaxes(title_text="Score (%)", range=[0, 105])
    return _apply_clean_layout(fig, "Student Learning Progress Over Time")


def plot_training_reward_curve(
    rewards: list[float],
    title: str,
    color: str = PALETTE["primary"],
    window: int = 25,
) -> go.Figure | None:
    """Plot raw episode rewards and moving average for RL training runs."""
    if not rewards:
        return None
    episodes = list(range(1, len(rewards) + 1))
    series = pd.Series(rewards, dtype=float)
    rolling = series.rolling(window=min(window, max(1, len(rewards))), min_periods=1).mean()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=rewards,
            mode="lines",
            name="Episode Reward",
            line={"color": color, "width": 1},
            opacity=0.28,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=rolling,
            mode="lines",
            name=f"Moving Avg ({min(window, len(rewards))} ep)",
            line={"color": color, "width": 3},
        )
    )
    fig.update_xaxes(title_text="Episode")
    fig.update_yaxes(title_text="Cumulative Reward")
    return _apply_clean_layout(fig, title)


def plot_training_metrics_curve(
    accuracies: list[float],
    mastery_gains: list[float],
    title: str,
) -> go.Figure | None:
    """Plot episode accuracy and mastery gain curves over training."""
    if not accuracies or not mastery_gains:
        return None
    n = min(len(accuracies), len(mastery_gains))
    episodes = list(range(1, n + 1))
    win = min(25, max(1, n))
    acc_smooth = pd.Series(accuracies[:n]).rolling(win, min_periods=1).mean() * 100.0
    gain_smooth = pd.Series(mastery_gains[:n]).rolling(win, min_periods=1).mean() * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=acc_smooth,
            mode="lines",
            name="Quiz Accuracy (%)",
            line={"color": PALETTE["primary"], "width": 2.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=gain_smooth,
            mode="lines",
            name="Mastery Gain (pp)",
            line={"color": PALETTE["secondary"], "width": 2.5},
        )
    )
    fig.update_xaxes(title_text="Episode")
    fig.update_yaxes(title_text="Percentage / Points")
    return _apply_clean_layout(fig, title)


def plot_algorithm_comparison(comparison_data: dict[str, Any]) -> tuple[go.Figure | None, go.Figure | None]:
    """Create Plotly charts comparing Q-Learning, DQN, and Random Baseline."""
    algos = comparison_data.get("algorithms", {})
    if not algos:
        return None, None

    label_map = {
        "random_baseline": "Random Baseline",
        "q_learning": "Q-Learning",
        "dqn": "DQN",
    }

    rows = []
    for key, metrics in algos.items():
        rows.append(
            {
                "Algorithm": label_map.get(key, key),
                "Mean Reward": metrics.get("mean_reward", 0.0),
                "Std Reward": metrics.get("std_reward", 0.0),
                "Quiz Accuracy (%)": metrics.get("mean_accuracy", 0.0) * 100.0,
                "Mastery Gain (%)": metrics.get("mean_mastery_gain", 0.0) * 100.0,
                "ZPD Quality (%)": metrics.get("recommendation_quality", 0.0) * 100.0,
                "Consistency (%)": metrics.get("learning_consistency", 0.0) * 100.0,
                "Training Time (s)": metrics.get("training_time_seconds", 0.0),
            }
        )
    df = pd.DataFrame(rows)

    reward_fig = go.Figure(
        data=[
            go.Bar(
                x=df["Algorithm"],
                y=df["Mean Reward"],
                error_y={"type": "data", "array": df["Std Reward"], "visible": True},
                marker_color=[PALETTE["slate"], PALETTE["primary"], PALETTE["secondary"]][: len(df)],
                text=df["Mean Reward"].round(2),
                textposition="outside",
            )
        ]
    )
    reward_fig.update_yaxes(title_text="Mean Episode Reward (+/- 1 SD)")
    _apply_clean_layout(reward_fig, "Algorithm Reward Comparison (Synthetic Evaluation)")

    melted = df.melt(
        id_vars="Algorithm",
        value_vars=["Quiz Accuracy (%)", "Mastery Gain (%)", "ZPD Quality (%)", "Consistency (%)"],
        var_name="Metric",
        value_name="Score (%)",
    )
    metrics_fig = px.bar(
        melted,
        x="Metric",
        y="Score (%)",
        color="Algorithm",
        barmode="group",
        text=melted["Score (%)"].round(1),
        color_discrete_sequence=[PALETTE["slate"], PALETTE["primary"], PALETTE["secondary"]],
    )
    metrics_fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    metrics_fig.update_yaxes(range=[0, 112])
    _apply_clean_layout(metrics_fig, "Multi-Metric Policy Comparison (%)")

    return reward_fig, metrics_fig


def plot_recommendation_distribution(dist_rows: list[dict[str, Any]]) -> go.Figure | None:
    """Plot stacked bar chart of recommended subjects and difficulties."""
    if not dist_rows:
        return None
    df = pd.DataFrame(dist_rows)
    fig = px.bar(
        df,
        x="subject_name",
        y="count",
        color="difficulty",
        barmode="stack",
        facet_col="algorithm" if df["algorithm"].nunique() > 1 else None,
        color_discrete_map={"Easy": "#10B981", "Medium": "#F59E0B", "Hard": "#EF4444"},
        labels={"subject_name": "Subject", "count": "Recommendations", "difficulty": "Difficulty"},
    )
    return _apply_clean_layout(fig, "Recommendation Distribution by Subject & Difficulty")


def plot_action_q_values(
    q_values: list[float],
    action_labels: list[str],
    chosen_action: int,
    title: str = "RL Policy Q-Values Across All 12 Actions",
) -> go.Figure | None:
    """Plot horizontal bar chart of RL Q-values highlighting the recommended action."""
    if not q_values or len(q_values) != len(action_labels):
        return None
    df = pd.DataFrame(
        {
            "Action": action_labels,
            "Q-Value": [round(float(v), 3) for v in q_values],
            "Selected": [
                "Recommended" if i == chosen_action else "Alternative"
                for i in range(len(action_labels))
            ],
        }
    ).sort_values("Q-Value", ascending=True)
    fig = px.bar(
        df,
        x="Q-Value",
        y="Action",
        color="Selected",
        orientation="h",
        text="Q-Value",
        color_discrete_map={"Recommended": PALETTE["primary"], "Alternative": "#CBD5E1"},
    )
    fig.update_traces(textposition="outside")
    return _apply_clean_layout(fig, title, height=400)


def create_matplotlib_reward_chart(
    q_rewards: list[float] | None,
    dqn_rewards: list[float] | None,
) -> plt.Figure | None:
    """Generate a Matplotlib figure comparing Q-Learning and DQN reward curves."""
    if not q_rewards and not dqn_rewards:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")

    def _plot_panel(ax: Any, rewards: list[float] | None, label: str, color: str) -> None:
        if not rewards:
            ax.text(0.5, 0.5, f"No {label} data yet", ha="center", va="center", color="#64748B")
            ax.set_title(label)
            ax.set_axis_off()
            return
        x = np.arange(1, len(rewards) + 1)
        s = pd.Series(rewards, dtype=float)
        ma = s.rolling(window=min(25, max(1, len(rewards))), min_periods=1).mean()
        ax.plot(x, rewards, color=color, alpha=0.22, linewidth=1.0, label="Episode")
        ax.plot(x, ma, color=color, linewidth=2.2, label="Moving Avg")
        ax.set_title(label, fontsize=11, fontweight="bold", color="#0F172A")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Reward")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=False, fontsize=8)

    _plot_panel(axes[0], q_rewards, "Q-Learning Training Curve", PALETTE["primary"])
    _plot_panel(axes[1], dqn_rewards, "DQN Training Curve", PALETTE["secondary"])
    fig.tight_layout()
    return fig
