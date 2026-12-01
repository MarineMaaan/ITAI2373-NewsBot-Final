"""Visualization helpers using Matplotlib/Seaborn and Plotly."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_category_distribution(
    df: pd.DataFrame, output_path: Optional[Path] = None
) -> plt.Figure:
    """Plot bar chart of article counts per category."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts = df["category"].value_counts().sort_index()
    sns.barplot(x=counts.index, y=counts.values, ax=ax, palette="crest", hue=counts.index, legend=False)
    ax.set_title("Article Distribution by Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Articles")
    plt.tight_layout()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: Sequence[str],
    title: str = "Held-Out Test Confusion Matrix",
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """Render annotated confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
    return fig


def plot_topic_prevalence(
    topic_summary: Sequence[dict[str, Any]], output_path: Optional[Path] = None
) -> plt.Figure:
    """Plot horizontal bar chart of discovered topic prevalence."""
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [t["label"] for t in topic_summary]
    values = [t["prevalence"] for t in topic_summary]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, values, color="#173B55")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Corpus Prevalence")
    ax.set_title("Topic Prevalence Across News Corpus")
    plt.tight_layout()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
    return fig


def plot_sentiment_evolution(
    evolution_df: pd.DataFrame, output_path: Optional[Path] = None
) -> plt.Figure:
    """Plot rolling sentiment compound score over sequence or timestamps."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(evolution_df["sequence_id"], evolution_df["rolling_mean"], color="#147D92", linewidth=2)
    ax.axhline(0.0, color="#888888", linestyle="--", linewidth=1)
    ax.set_title("Sentiment Evolution (Rolling Compound Polarity)")
    ax.set_xlabel("Article Sequence")
    ax.set_ylabel("Rolling Sentiment")
    plt.tight_layout()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
    return fig
