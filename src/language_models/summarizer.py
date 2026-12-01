"""Extractive and abstractive transformer-based news article summarization."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data_processing.text_preprocessor import clean_text

logger = logging.getLogger(__name__)


class NewsSummarizer:
    """Generates concise article summaries using transformer or TF-IDF TextRank fallback."""

    def __init__(
        self,
        model_name: str = "facebook/bart-large-cnn",
        use_transformer: bool = False,
    ) -> None:
        self.model_name = model_name
        self.use_transformer = use_transformer
        self._hf_pipeline: Optional[Any] = None

    def _get_hf_pipeline(self) -> Optional[Any]:
        if not self.use_transformer:
            return None
        if self._hf_pipeline is None:
            try:
                from transformers import pipeline

                self._hf_pipeline = pipeline("summarization", model=self.model_name)
            except Exception as exc:  # pragma: no cover
                logger.warning("Transformer summarizer unavailable (%s); using extractive mode.", exc)
                self.use_transformer = False
                return None
        return self._hf_pipeline

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip().split()) >= 4]
        return parts if parts else [text]

    def extractive_summarize(self, text: str, num_sentences: int = 3) -> Dict[str, Any]:
        """Rank sentences via TF-IDF centroid similarity and positional lead bias."""
        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError("Cannot summarize empty text.")
        sentences = self._split_sentences(cleaned)
        if len(sentences) <= num_sentences:
            return {
                "summary": " ".join(sentences),
                "method": "extractive-full",
                "compression_ratio": 1.0,
                "sentence_count": len(sentences),
            }

        vectorizer = TfidfVectorizer(stop_words="english")
        try:
            mat = vectorizer.fit_transform(sentences)
            centroid = np.asarray(mat.mean(axis=0)).ravel()
            sim_scores = np.asarray(mat @ centroid).ravel()
        except ValueError:
            sim_scores = np.ones(len(sentences), dtype=float)

        # News articles carry strong lead bias in opening sentences
        position_bonus = np.array([1.0 / (1.0 + 0.25 * idx) for idx in range(len(sentences))])
        combined = 0.75 * sim_scores + 0.25 * position_bonus
        selected_idx = sorted(np.argsort(combined)[::-1][:num_sentences].tolist())
        summary = " ".join(sentences[i] for i in selected_idx)
        return {
            "summary": summary,
            "method": "extractive-tfidf-centroid",
            "compression_ratio": round(len(summary) / max(1, len(cleaned)), 4),
            "sentence_count": len(selected_idx),
        }

    def summarize(
        self,
        text: str,
        num_sentences: int = 3,
        max_length: int = 130,
        min_length: int = 35,
    ) -> Dict[str, Any]:
        """Summarize an article via transformer pipeline (if enabled) or extractive ranking."""
        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError("Cannot summarize empty text.")
        pipe = self._get_hf_pipeline()
        if pipe is not None and len(cleaned.split()) >= 40:
            try:
                out = pipe(
                    cleaned[:3500],
                    max_length=max_length,
                    min_length=min_length,
                    do_sample=False,
                )[0]["summary_text"]
                return {
                    "summary": out.strip(),
                    "method": f"abstractive:{self.model_name}",
                    "compression_ratio": round(len(out) / max(1, len(cleaned)), 4),
                    "sentence_count": len(self._split_sentences(out)),
                }
            except Exception as exc:  # pragma: no cover
                logger.warning("Transformer summary failed (%s); falling back to extractive.", exc)

        return self.extractive_summarize(cleaned, num_sentences=num_sentences)
