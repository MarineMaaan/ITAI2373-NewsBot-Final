"""Response formatter and personalized briefing generator for conversational queries."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence


class ResponseGenerator:
    """Formats structured NLP query results into concise natural language responses."""

    def generate(
        self,
        intent: str,
        slots: Dict[str, Any],
        matches: Sequence[Dict[str, Any]],
        extra: Optional[Dict[str, Any]] = None,
        user_interests: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Build human-readable reply, bullet insights, and machine-readable data payload."""
        extra = extra or {}

        if intent == "general_help":
            text = (
                "I can classify and filter news articles (e.g., 'Show me positive tech news from this week'), "
                "summarize coverage, explore LDA/NMF topics, analyze sentiment trends, inspect named entities, "
                "translate non-English articles, evaluate bias/claims, and export reports."
            )
            return {"answer": text, "intent": intent, "matches": [], "suggestions": self._suggestions()}

        if intent == "topic_explore" and extra.get("topics"):
            topic_lines = [
                f"- Topic {t['topic_id']} (weight {t.get('prevalence', 0):.2%}): {', '.join(w['word'] for w in t['top_words'][:5])}"
                for t in extra["topics"][:5]
            ]
            answer = "Top discovered corpus themes:\n" + "\n".join(topic_lines)
            return {"answer": answer, "intent": intent, "topics": extra["topics"][:5], "suggestions": self._suggestions()}

        if intent == "sentiment_trend" and extra.get("sentiment_summary"):
            summary = extra["sentiment_summary"]
            answer = (
                f"Sentiment summary across {summary.get('count', 0)} matching article(s): "
                f"mean compound score {summary.get('mean_compound', 0.0):+.3f} "
                f"(positive={summary.get('positive', 0)}, neutral={summary.get('neutral', 0)}, "
                f"negative={summary.get('negative', 0)})."
            )
            return {"answer": answer, "intent": intent, "sentiment_summary": summary, "matches": list(matches[:5]), "suggestions": self._suggestions()}

        if intent == "export_report":
            export_path = extra.get("export_path", "data/results/conversational_export.json")
            answer = f"Prepared structured report export ({len(matches)} matching record(s)) -> {export_path}."
            return {"answer": answer, "intent": intent, "export_path": export_path, "matches": list(matches[:5])}

        if not matches:
            filter_desc = ", ".join(f"{k}={v}" for k, v in slots.items() if k != "limit") or "your criteria"
            answer = (
                f"No indexed articles matched {filter_desc}. "
                "Upload or analyze articles in the workspace, or broaden your category/sentiment filter."
            )
            return {"answer": answer, "intent": intent, "matches": [], "suggestions": self._suggestions()}

        lines: List[str] = [f"Found {len(matches)} matching article(s):"]
        for idx, item in enumerate(matches[:5], start=1):
            cat = item.get("category", "unknown").title()
            sent = item.get("sentiment_label", "neutral")
            score = item.get("sentiment", 0.0)
            snippet = item.get("summary") or item.get("text", "")[:140]
            lines.append(f"{idx}. [{cat} | {sent} ({score:+.2f})] {snippet}...")

        if user_interests:
            lines.append(f"Personalized priority applied for: {', '.join(user_interests)}.")

        return {
            "answer": "\n".join(lines),
            "intent": intent,
            "slots": slots,
            "matches": list(matches[:5]),
            "extra": extra,
            "suggestions": self._suggestions(),
        }

    @staticmethod
    def _suggestions() -> List[str]:
        return [
            "Show me positive tech news from this week",
            "Summarize the top business stories",
            "What are the main discovered topics?",
            "Show sentiment trends for politics",
            "Export current findings as JSON",
        ]
