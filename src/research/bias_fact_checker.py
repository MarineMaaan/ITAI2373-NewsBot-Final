"""Research extension: Bias detection, claim fact-checking, and user personalization."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data_processing.text_preprocessor import clean_text

SENSATIONAL_LEXICON = {
    "shocking", "outrageous", "disaster", "catastrophic", "unprecedented", "slammed",
    "blasted", "destroyed", "miracle", "skyrocketed", "plummeted", "radical", "extremist",
}
HEDGING_LEXICON = {
    "reportedly", "allegedly", "according", "estimated", "suggested", "appeared",
    "roughly", "approximately", "analysts", "spokesperson",
}
POLITICAL_FRAMING_LEFT = {"inequality", "welfare", "union", "progressive", "climate", "public"}
POLITICAL_FRAMING_RIGHT = {"deregulation", "free-market", "taxpayer", "traditional", "border", "fiscal"}


class BiasDetector:
    """Quantifies sensationalism, hedging, and political/cultural framing signals."""

    def analyze_bias(self, text: str) -> Dict[str, Any]:
        """Compute interpretable bias indicators without claiming ground-truth political stance."""
        cleaned = clean_text(text)
        words = re.findall(r"[a-zA-Z-]+", cleaned.lower())
        n = max(1, len(words))

        sensational_hits = [w for w in words if w in SENSATIONAL_LEXICON]
        hedging_hits = [w for w in words if w in HEDGING_LEXICON]
        left_hits = [w for w in words if w in POLITICAL_FRAMING_LEFT]
        right_hits = [w for w in words if w in POLITICAL_FRAMING_RIGHT]

        sensational_score = min(1.0, len(sensational_hits) / max(3.0, n * 0.04))
        hedging_score = min(1.0, len(hedging_hits) / max(3.0, n * 0.04))
        framing_balance = (len(right_hits) - len(left_hits)) / max(1, len(right_hits) + len(left_hits))

        objectivity_score = max(0.0, min(1.0, 1.0 - 0.65 * sensational_score + 0.2 * hedging_score))
        label = (
            "high_loaded_language"
            if sensational_score >= 0.5
            else "moderate_framing"
            if sensational_score >= 0.25 or abs(framing_balance) >= 0.5
            else "predominantly_neutral"
        )
        return {
            "bias_label": label,
            "objectivity_score": round(float(objectivity_score), 4),
            "sensationalism_score": round(float(sensational_score), 4),
            "hedging_score": round(float(hedging_score), 4),
            "framing_skew": round(float(framing_balance), 4),
            "loaded_terms": sorted(set(sensational_hits))[:10],
            "caveat": "Lexical framing indicator only; human editorial judgment is required.",
        }


class FactChecker:
    """Extracts factual claims and cross-references against a reliable reference corpus."""

    def __init__(
        self,
        reference_corpus: Optional[Sequence[Dict[str, str]]] = None,
        embedder: Optional[Any] = None,
    ) -> None:
        self.embedder = embedder
        self.reference_corpus: List[Dict[str, str]] = list(reference_corpus) if reference_corpus else []

    def set_reference_corpus(self, documents: Sequence[Dict[str, str]]) -> None:
        """Register verified reference articles ({'source': ..., 'text': ...})."""
        self.reference_corpus = list(documents)

    @staticmethod
    def extract_claims(text: str, max_claims: int = 5) -> List[str]:
        """Select sentences containing numbers, dates, percentages, or attribution verbs."""
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_text(text)) if s.strip()]
        scored = []
        for sent in sentences:
            has_num = bool(re.search(r"\d+(?:\.\d+)?%?|\$\d+", sent))
            has_attrib = any(v in sent.lower() for v in ("said", "reported", "announced", "confirmed", "rose", "fell"))
            score = int(has_num) * 2 + int(has_attrib)
            if score > 0 or len(sent.split()) >= 10:
                scored.append((score, sent))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [s for _, s in scored[:max_claims]]

    def verify_article(self, text: str) -> Dict[str, Any]:
        """Cross-reference extracted claims against registered reference sources."""
        claims = self.extract_claims(text)
        if not claims:
            return {"claims": [], "status": "no_checkable_claims_extracted"}

        if not self.reference_corpus:
            return {
                "claims": [{"claim": c, "status": "unverified_no_reference_corpus", "support_score": 0.0} for c in claims],
                "status": "reference_corpus_required_for_corroboration",
            }

        ref_texts = [clean_text(d.get("text", "")) for d in self.reference_corpus]
        vec = TfidfVectorizer(stop_words="english")
        mat = vec.fit_transform([*claims, *ref_texts])
        sims = cosine_similarity(mat[: len(claims)], mat[len(claims) :])

        checked: List[Dict[str, Any]] = []
        for idx, claim in enumerate(claims):
            best_ref_idx = int(np.argmax(sims[idx]))
            best_score = float(sims[idx, best_ref_idx])
            status = (
                "corroborated"
                if best_score >= 0.35
                else "partially_related"
                if best_score >= 0.18
                else "uncorroborated"
            )
            checked.append(
                {
                    "claim": claim,
                    "status": status,
                    "support_score": round(best_score, 4),
                    "closest_source": self.reference_corpus[best_ref_idx].get("source", f"ref-{best_ref_idx}"),
                }
            )
        return {"claims": checked, "status": "cross_referenced"}


class UserPersonalizer:
    """Adapts newsroom rankings and topic recommendations to individual reader feedback."""

    def __init__(self, initial_interests: Optional[Dict[str, float]] = None) -> None:
        self.category_weights: Counter = Counter(initial_interests or {})
        self.keyword_weights: Counter = Counter()

    def record_interaction(self, category: str, keywords: Sequence[str] = (), weight: float = 1.0) -> None:
        """Update reader preference profile from clicks, saves, or explicit topic tags."""
        if category:
            self.category_weights[category.lower()] += weight
        for kw in keywords:
            if kw.strip():
                self.keyword_weights[kw.strip().lower()] += weight * 0.5

    def rank_articles(self, articles: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Score and sort analyzed articles by alignment with reader preference profile."""
        ranked: List[Dict[str, Any]] = []
        for art in articles:
            cat = str(art.get("classification", {}).get("category", art.get("category", ""))).lower()
            text_l = str(art.get("text", "")).lower()
            cat_score = float(self.category_weights.get(cat, 0.0))
            kw_score = sum(float(w) for kw, w in self.keyword_weights.items() if kw in text_l)
            total = cat_score + kw_score
            enriched = dict(art)
            enriched["personalization_score"] = round(total, 4)
            ranked.append(enriched)
        ranked.sort(key=lambda a: a["personalization_score"], reverse=True)
        return ranked
