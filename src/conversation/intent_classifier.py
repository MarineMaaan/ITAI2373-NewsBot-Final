"""Intent classification and slot extraction for natural language newsroom queries."""

from __future__ import annotations

import re
from typing import Any, Dict, List

INTENT_PATTERNS: Dict[str, tuple[str, ...]] = {
    "filter_articles": ("show me", "find", "list", "articles", "news", "stories", "positive", "negative"),
    "summarize": ("summarize", "summary", "brief", "tl;dr", "recap", "overview"),
    "topic_explore": ("topic", "topics", "theme", "themes", "trending", "discover", "cluster"),
    "sentiment_trend": ("sentiment", "tone", "emotion", "mood", "feel", "evolution", "trend"),
    "entity_lookup": ("entity", "entities", "who", "organization", "company", "person", "relationship"),
    "compare_languages": ("translate", "language", "spanish", "french", "german", "multilingual", "cross-lingual"),
    "fact_bias_check": ("bias", "fact", "verify", "claim", "credible", "slanted", "neutrality"),
    "export_report": ("export", "download", "report", "csv", "json", "pdf", "save"),
    "general_help": ("help", "what can you do", "capabilities", "commands", "how"),
}

CATEGORY_KEYWORDS = {
    "business": ("business", "economy", "finance", "market", "corporate", "bank"),
    "entertainment": ("entertainment", "film", "movie", "music", "cinema", "tv", "celebrity"),
    "politics": ("politics", "political", "government", "election", "parliament", "policy"),
    "sport": ("sport", "sports", "football", "soccer", "match", "tournament", "olympic"),
    "tech": ("tech", "technology", "software", "ai", "computing", "digital", "cyber"),
}


class IntentClassifier:
    """Hybrid keyword/regex intent detector and parameter extractor for NewsBot 2.0."""

    def classify(self, query: str) -> Dict[str, Any]:
        """Classify user query intent and extract category, sentiment, and time filters."""
        lower = query.lower().strip()
        if not lower:
            return {"intent": "general_help", "confidence": 1.0, "slots": {}}

        scores: Dict[str, int] = {
            intent: sum(1 for kw in kws if kw in lower)
            for intent, kws in INTENT_PATTERNS.items()
        }
        best_intent = max(scores, key=scores.get)
        best_score = scores[best_intent]
        if best_score == 0:
            best_intent = "filter_articles"
            confidence = 0.45
        else:
            total = max(1, sum(scores.values()))
            confidence = round(min(0.99, 0.50 + 0.50 * (best_score / total)), 4)

        slots = self._extract_slots(query, lower)
        return {
            "intent": best_intent,
            "confidence": confidence,
            "slots": slots,
            "all_scores": scores,
        }

    @staticmethod
    def _extract_slots(raw_query: str, lower: str) -> Dict[str, Any]:
        slots: Dict[str, Any] = {}
        for category, kws in CATEGORY_KEYWORDS.items():
            if any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in kws):
                slots["category"] = category
                break

        if any(w in lower for w in ("positive", "optimistic", "upbeat", "good")):
            slots["sentiment"] = "positive"
        elif any(w in lower for w in ("negative", "critical", "pessimistic", "bad")):
            slots["sentiment"] = "negative"
        elif "neutral" in lower:
            slots["sentiment"] = "neutral"

        if any(p in lower for p in ("this week", "recent", "latest", "today", "past week")):
            slots["timeframe"] = "recent"

        # Capture capitalized entity hints from raw query
        cap_entities = re.findall(r"\b[A-Z][a-zA-Z]{2,}(?:\s+[A-Z][a-zA-Z]{2,})*\b", raw_query)
        stop_caps = {"Show", "Find", "List", "Summarize", "Tell", "What", "How", "Compare"}
        entities = [e for e in cap_entities if e not in stop_caps]
        if entities:
            slots["entities"] = entities

        limit_match = re.search(r"\btop\s+(\d+)\b", lower)
        slots["limit"] = int(limit_match.group(1)) if limit_match else 5
        return slots
