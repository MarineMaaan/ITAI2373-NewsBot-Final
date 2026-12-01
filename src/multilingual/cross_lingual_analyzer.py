"""Cross-language news comparison, translation integration, and cultural context analysis."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from src.multilingual.language_detector import LanguageDetector
from src.multilingual.translator import NewsTranslator

CULTURAL_FRAMING_INDICATORS: Dict[str, set[str]] = {
    "policy_regulatory": {"regulation", "parliament", "law", "eu", "policy", "public", "state", "commission"},
    "market_commercial": {"market", "shares", "investor", "profit", "quarterly", "valuation", "ceo", "growth"},
    "civic_social": {"workers", "union", "community", "voters", "citizens", "strike", "protest", "welfare"},
}


class CrossLingualAnalyzer:
    """Analyzes multilingual articles, compares regional coverage, and assesses cultural framing."""

    def __init__(
        self,
        detector: Optional[LanguageDetector] = None,
        translator: Optional[NewsTranslator] = None,
    ) -> None:
        self.detector = detector or LanguageDetector()
        self.translator = translator or NewsTranslator()

    def process_article(
        self,
        text: str,
        classifier: Optional[Any] = None,
        target_lang: str = "en",
    ) -> Dict[str, Any]:
        """Detect language, translate if non-English, classify, and score framing."""
        detection = self.detector.detect(text)
        src_lang = str(detection["language"])

        if src_lang != target_lang:
            trans = self.translator.translate(text, target_lang=target_lang, source_lang=src_lang)
            working_text = trans["translated_text"]
        else:
            trans = {"translated_text": text, "source_lang": src_lang, "target_lang": target_lang, "method": "identity"}
            working_text = text

        prediction = classifier.predict(working_text) if classifier is not None else None
        sentiment = classifier.get_sentiment(working_text) if classifier is not None else None
        framing = self.assess_cultural_context(working_text, src_lang)

        return {
            "detection": detection,
            "translation": trans,
            "classification": prediction,
            "sentiment": sentiment,
            "cultural_context": framing,
        }

    def assess_cultural_context(self, english_text: str, source_lang: str) -> Dict[str, Any]:
        """Measure framing orientation (regulatory, market, civic) for regional comparison."""
        tokens = set(english_text.lower().split())
        scores = {
            frame: int(sum(w in tokens for w in kws))
            for frame, kws in CULTURAL_FRAMING_INDICATORS.items()
        }
        dominant_frame = max(scores, key=scores.get) if max(scores.values()) > 0 else "neutral_factual"
        return {
            "source_language": source_lang,
            "framing_counts": scores,
            "dominant_framing": dominant_frame,
        }

    def compare_sources(
        self,
        articles: Sequence[Dict[str, str]],
        classifier: Optional[Any] = None,
    ) -> pd.DataFrame:
        """Compare topic, sentiment, and framing across a multilingual set of articles."""
        rows: List[Dict[str, Any]] = []
        for idx, item in enumerate(articles):
            text = item["text"]
            source_name = item.get("source", f"Source-{idx + 1}")
            res = self.process_article(text, classifier=classifier)
            rows.append(
                {
                    "source": source_name,
                    "detected_language": res["detection"]["language_name"],
                    "language_code": res["detection"]["language"],
                    "translation_method": res["translation"]["method"],
                    "predicted_category": (
                        res["classification"]["category"] if res["classification"] else "n/a"
                    ),
                    "sentiment_compound": (
                        res["sentiment"]["compound"] if res["sentiment"] else 0.0
                    ),
                    "dominant_framing": res["cultural_context"]["dominant_framing"],
                }
            )
        return pd.DataFrame(rows)

    def summarize_regional_coverage(self, comparison_df: pd.DataFrame) -> Dict[str, Any]:
        """Summarize cross-language agreement and sentiment divergence."""
        if comparison_df.empty:
            return {"languages": 0, "category_agreement": 0.0, "sentiment_spread": 0.0}
        cat_counts = Counter(comparison_df["predicted_category"])
        top_share = cat_counts.most_common(1)[0][1] / len(comparison_df)
        spread = float(comparison_df["sentiment_compound"].max() - comparison_df["sentiment_compound"].min())
        return {
            "languages": int(comparison_df["language_code"].nunique()),
            "category_agreement": round(float(top_share), 4),
            "sentiment_spread": round(spread, 4),
            "framing_distribution": comparison_df["dominant_framing"].value_counts().to_dict(),
        }
