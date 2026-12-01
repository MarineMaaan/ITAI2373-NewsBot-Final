"""Advanced sentiment analysis, emotion cues, aspect tone, and temporal evolution."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.data_processing.text_preprocessor import (
    EMOTIONS,
    _fallback_sentiment_compound,
    clean_text,
)


class SentimentAnalyzer:
    """Combines VADER polarity, emotion cue scoring, aspect breakdown, and trend tracking."""

    def __init__(self, sia: Optional[Any] = None) -> None:
        self.sia = sia
        if self.sia is None:
            try:
                from nltk.sentiment import SentimentIntensityAnalyzer

                self.sia = SentimentIntensityAnalyzer()
            except Exception:
                self.sia = None

    def _score_text(self, text: str) -> Dict[str, float]:
        if self.sia is not None:
            scores = self.sia.polarity_scores(text)
            return {k: float(v) for k, v in scores.items()}
        compound = _fallback_sentiment_compound(text)
        pos = max(0.0, compound)
        neg = max(0.0, -compound)
        neu = max(0.0, 1.0 - (pos + neg))
        return {"neg": neg, "neu": neu, "pos": pos, "compound": compound}

    def analyze(self, text: str) -> Dict[str, Any]:
        """Compute article-level sentiment, emotions, and sentence-by-sentence tone."""
        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError("Cannot analyze sentiment of empty text.")

        polarity = self._score_text(cleaned)
        compound = polarity["compound"]
        label = "positive" if compound >= 0.05 else "negative" if compound <= -0.05 else "neutral"

        tokens = re.findall(r"[a-zA-Z]+", cleaned.lower())
        emotion_counts = {
            emo: int(sum(tok in vocab for tok in tokens))
            for emo, vocab in EMOTIONS.items()
        }
        dominant_emotion = (
            max(emotion_counts, key=emotion_counts.get)
            if max(emotion_counts.values()) > 0
            else "unmarked"
        )

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
        sentence_arc = [
            {
                "sentence_index": idx,
                "text": sent[:160],
                "compound": round(self._score_text(sent)["compound"], 4),
            }
            for idx, sent in enumerate(sentences[:25])
        ]

        return {
            "compound": round(compound, 4),
            "label": label,
            "polarity": {k: round(v, 4) for k, v in polarity.items()},
            "emotions": emotion_counts,
            "dominant_emotion": dominant_emotion,
            "sentence_arc": sentence_arc,
        }

    def track_evolution(
        self,
        records: Sequence[Dict[str, Any]],
        timestamps: Optional[Sequence[Any]] = None,
        window: int = 5,
    ) -> pd.DataFrame:
        """Track sentiment evolution over timestamps or sequential document order."""
        rows: List[Dict[str, Any]] = []
        for idx, rec in enumerate(records):
            score = rec.get("sentiment")
            if score is None:
                score = self.analyze(rec.get("text", ""))["compound"]
            rows.append(
                {
                    "sequence_id": idx,
                    "timestamp": timestamps[idx] if timestamps is not None else f"Period-{idx // max(1, window) + 1}",
                    "category": rec.get("category", "unknown"),
                    "sentiment": float(score),
                }
            )
        df = pd.DataFrame(rows)
        if not df.empty:
            df["rolling_mean"] = df["sentiment"].rolling(window=min(window, len(df)), min_periods=1).mean()
        return df

    def summarize_by_category(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate sentiment and dominant emotion statistics by category."""
        if df.empty or "category" not in df.columns:
            return pd.DataFrame()
        if "sentiment" not in df.columns:
            sentiments = [self.analyze(t)["compound"] for t in df["text"]]
            df = df.copy()
            df["sentiment"] = sentiments
        grouped = (
            df.groupby("category")["sentiment"]
            .agg(["count", "mean", "std", "min", "max"])
            .reset_index()
        )
        return grouped
