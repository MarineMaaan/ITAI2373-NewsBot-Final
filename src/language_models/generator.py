"""Content enhancement, contextual enrichment, and automated insight generation."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.language_models.summarizer import NewsSummarizer


class ContentGenerator:
    """Produces executive newsroom insights, contextual tags, and structured briefings."""

    def __init__(self, summarizer: Optional[NewsSummarizer] = None) -> None:
        self.summarizer = summarizer or NewsSummarizer()

    def enhance_article(self, analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Expand an analyzed article record with contextual bullets and editorial tags."""
        classification = analysis.get("classification", {})
        sentiment = analysis.get("sentiment", {})
        entities = analysis.get("entities", {}).get("entities", [])
        topics = analysis.get("topics", [])
        text = analysis.get("text", "")

        summary_info = analysis.get("summary") or (
            self.summarizer.summarize(text, num_sentences=2) if text else {"summary": ""}
        )

        entity_names = []
        seen = set()
        for ent in entities:
            name = ent.get("text", "")
            if name and name.lower() not in seen:
                seen.add(name.lower())
                entity_names.append(f"{name} ({ent.get('label', 'ENT')})")

        topic_keywords = []
        for t in topics[:2]:
            topic_keywords.extend(t.get("keywords", [])[:3])

        tags = sorted(
            {
                classification.get("category", "general"),
                sentiment.get("label", "neutral"),
                *[kw for kw in topic_keywords if kw],
            }
        )

        highlights = [
            f"Primary classification: {classification.get('category', 'unknown').title()} "
            f"({classification.get('subcategory', 'General')}, "
            f"confidence={classification.get('confidence', 0.0):.2%}).",
            f"Tone profile: {sentiment.get('label', 'neutral')} "
            f"(compound={sentiment.get('compound', 0.0):+.3f}, "
            f"dominant emotion={sentiment.get('dominant_emotion', 'unmarked')}).",
        ]
        if entity_names:
            highlights.append("Key actors/places: " + ", ".join(entity_names[:6]) + ".")
        if classification.get("review_required"):
            highlights.append("Editorial flag: Low classification margin; route for human review.")

        return {
            "headline_summary": summary_info.get("summary", ""),
            "editorial_highlights": highlights,
            "recommended_tags": tags[:10],
            "context_note": (
                "Automated NLP synthesis combines lexical classification, VADER/lexicon tone, "
                "named entities, and topic modeling. Verify factual claims against primary sources."
            ),
        }

    def generate_corpus_insights(self, analyzed_records: Sequence[Dict[str, Any]]) -> List[str]:
        """Identify macro patterns, category shares, sentiment shifts, and entity leaders."""
        if not analyzed_records:
            return ["No analyzed articles available for insight generation."]

        categories = Counter(
            r.get("classification", {}).get("category", r.get("category", "unknown"))
            for r in analyzed_records
        )
        sentiments = [
            float(r.get("sentiment", {}).get("compound", r.get("sentiment", 0.0)))
            if isinstance(r.get("sentiment"), dict)
            else float(r.get("sentiment", 0.0))
            for r in analyzed_records
        ]
        review_count = sum(
            1 for r in analyzed_records if r.get("classification", {}).get("review_required")
        )

        entity_counter: Counter = Counter()
        for r in analyzed_records:
            ents = (
                r.get("entities", {}).get("entities", [])
                if isinstance(r.get("entities"), dict)
                else r.get("entities", [])
            )
            for e in ents:
                entity_counter[e.get("text", "")] += 1

        top_cat, top_cat_count = categories.most_common(1)[0]
        insights = [
            f"Analyzed {len(analyzed_records)} articles across {len(categories)} categories; "
            f"largest share is '{top_cat}' ({top_cat_count} articles, "
            f"{top_cat_count / len(analyzed_records):.1%}).",
            f"Mean corpus sentiment compound score is {float(np.mean(sentiments)):+.3f} "
            f"(std={float(np.std(sentiments)):.3f}).",
            f"{review_count} article(s) ({review_count / len(analyzed_records):.1%}) fell below the "
            "validation margin threshold and are flagged for editorial review.",
        ]
        if entity_counter:
            top_ents = ", ".join(f"{name} ({cnt})" for name, cnt in entity_counter.most_common(5))
            insights.append(f"Most frequently mentioned entities: {top_ents}.")
        return insights
