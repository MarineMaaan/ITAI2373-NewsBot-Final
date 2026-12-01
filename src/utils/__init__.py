"""Shared visualization, evaluation, and export utilities."""

from src.utils.evaluation import (
    evaluate_classifier,
    evaluate_topic_diversity,
    paired_bootstrap_ci,
    summarize_confusion_matrix,
)
from src.utils.export import ReportExporter
from src.utils.visualization import (
    plot_category_distribution,
    plot_confusion_matrix,
    plot_sentiment_evolution,
    plot_topic_prevalence,
)

__all__ = [
    "ReportExporter",
    "evaluate_classifier",
    "evaluate_topic_diversity",
    "paired_bootstrap_ci",
    "plot_category_distribution",
    "plot_confusion_matrix",
    "plot_sentiment_evolution",
    "plot_topic_prevalence",
    "summarize_confusion_matrix",
]
