"""Natural language query processor with conversation context and personalization."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from src.conversation.intent_classifier import IntentClassifier
from src.conversation.response_generator import ResponseGenerator


SAMPLE_BOOTSTRAP_CORPUS: List[Dict[str, Any]] = [
    {
        "article_id": "demo-1",
        "category": "tech",
        "text": "A software company unveiled a next-generation AI processor that boosts efficiency and lowers cloud power consumption. Engineers celebrated strong benchmark gains.",
        "summary": "Software maker launches energy-efficient AI chip with strong benchmark gains.",
        "sentiment": 0.62,
        "sentiment_label": "positive",
        "entities": [{"text": "AI", "label": "ORG"}],
        "timeframe": "recent",
    },
    {
        "article_id": "demo-2",
        "category": "business",
        "text": "Global equity markets rallied after central banks signaled stable interest rates and major banks reported stronger quarterly profits.",
        "summary": "Markets rose as central banks held rates steady and bank earnings beat expectations.",
        "sentiment": 0.54,
        "sentiment_label": "positive",
        "entities": [],
        "timeframe": "recent",
    },
    {
        "article_id": "demo-3",
        "category": "sport",
        "text": "The championship football club secured a dramatic victory at the national stadium after its striker scored twice in the final twenty minutes.",
        "summary": "Football club clinches championship victory with two late goals.",
        "sentiment": 0.71,
        "sentiment_label": "positive",
        "entities": [],
        "timeframe": "recent",
    },
    {
        "article_id": "demo-4",
        "category": "politics",
        "text": "Lawmakers debated digital privacy legislation in parliament amid concerns over regulatory enforcement and compliance costs for small firms.",
        "summary": "Parliament debates digital privacy bill amid compliance cost concerns.",
        "sentiment": -0.18,
        "sentiment_label": "negative",
        "entities": [{"text": "Parliament", "label": "ORG"}],
        "timeframe": "recent",
    },
    {
        "article_id": "demo-5",
        "category": "entertainment",
        "text": "An independent animated film won the top festival award, earning praise from critics for its soundtrack and visual storytelling.",
        "summary": "Independent animated film takes top festival prize for soundtrack and visuals.",
        "sentiment": 0.78,
        "sentiment_label": "positive",
        "entities": [],
        "timeframe": "recent",
    },
]


class QueryProcessor:
    """Stateful conversational query engine supporting multi-turn context and personalization."""

    def __init__(
        self,
        corpus: Optional[Sequence[Dict[str, Any]]] = None,
        topic_modeler: Optional[Any] = None,
        embedder: Optional[Any] = None,
    ) -> None:
        self.intent_classifier = IntentClassifier()
        self.response_generator = ResponseGenerator()
        self.corpus: List[Dict[str, Any]] = list(corpus) if corpus else list(SAMPLE_BOOTSTRAP_CORPUS)
        self.topic_modeler = topic_modeler
        self.embedder = embedder

        self.history: List[Dict[str, Any]] = []
        self.context: Dict[str, Any] = {}
        self.user_interests: List[str] = []

    def set_corpus(self, records: Sequence[Dict[str, Any]]) -> None:
        """Attach an analyzed corpus of article dicts to the conversational engine."""
        self.corpus = list(records)

    def set_user_interests(self, interests: Sequence[str]) -> None:
        """Set personalized topic/category preferences used to rank query matches."""
        self.user_interests = [i.strip().lower() for i in interests if i.strip()]

    def reset_context(self) -> None:
        """Clear multi-turn conversation history and active slot context."""
        self.history.clear()
        self.context.clear()

    def _filter_corpus(self, slots: Dict[str, Any], raw_query: str) -> List[Dict[str, Any]]:
        candidates = list(self.corpus)

        category = slots.get("category")
        if category:
            candidates = [r for r in candidates if str(r.get("category", "")).lower() == category]

        sentiment = slots.get("sentiment")
        if sentiment:
            candidates = [
                r for r in candidates if str(r.get("sentiment_label", "")).lower() == sentiment
            ]

        entities = slots.get("entities") or []
        if entities:
            ent_lower = [e.lower() for e in entities]
            ent_matches = []
            for rec in candidates:
                text_l = rec.get("text", "").lower()
                ent_texts = " ".join(e.get("text", "").lower() for e in rec.get("entities", []))
                if any(el in text_l or el in ent_texts for el in ent_lower):
                    ent_matches.append(rec)
            if ent_matches:
                candidates = ent_matches

        # Semantic rerank when embedder is fitted and query has non-trivial content
        if self.embedder is not None and getattr(self.embedder, "corpus_embeddings", None) is not None:
            sem_hits = {h["doc_index"]: h["similarity"] for h in self.embedder.search_similar(raw_query, top_k=10)}
            for idx, rec in enumerate(candidates):
                rec = dict(rec)
                rec["_rank_score"] = sem_hits.get(idx, 0.0)
        else:
            candidates = [dict(r) for r in candidates]

        # Apply personalized interest boost
        if self.user_interests:
            for rec in candidates:
                cat = str(rec.get("category", "")).lower()
                txt = str(rec.get("text", "")).lower()
                boost = 1.0 if cat in self.user_interests or any(i in txt for i in self.user_interests) else 0.0
                rec["_rank_score"] = rec.get("_rank_score", 0.0) + boost
            candidates.sort(key=lambda r: r.get("_rank_score", 0.0), reverse=True)

        limit = int(slots.get("limit", 5))
        return candidates[:limit]

    def process(self, user_query: str, return_structured: bool = False) -> Any:
        """Process a natural language query with multi-turn slot carryover."""
        if not user_query or not user_query.strip():
            raise ValueError("Query cannot be empty.")

        parsed = self.intent_classifier.classify(user_query)
        intent = parsed["intent"]
        slots = dict(parsed["slots"])

        # Carry over previous category/entity context on follow-up pronouns
        lower = user_query.lower()
        if any(p in lower for p in ("those", "them", "same", "more about", "that category")):
            if "category" not in slots and "category" in self.context:
                slots["category"] = self.context["category"]

        if "category" in slots:
            self.context["category"] = slots["category"]
        self.context["last_intent"] = intent

        matches = self._filter_corpus(slots, user_query)
        extra: Dict[str, Any] = {}

        if intent == "topic_explore" and self.topic_modeler is not None and self.topic_modeler.model is not None:
            extra["topics"] = self.topic_modeler.visualize_topics().get("topics", [])

        if intent == "sentiment_trend":
            target = matches if matches else self.corpus
            scores = [float(r.get("sentiment", 0.0)) for r in target]
            extra["sentiment_summary"] = {
                "count": len(target),
                "mean_compound": sum(scores) / max(1, len(scores)),
                "positive": sum(1 for r in target if r.get("sentiment_label") == "positive"),
                "neutral": sum(1 for r in target if r.get("sentiment_label") == "neutral"),
                "negative": sum(1 for r in target if r.get("sentiment_label") == "negative"),
            }

        response = self.response_generator.generate(
            intent=intent,
            slots=slots,
            matches=matches,
            extra=extra,
            user_interests=self.user_interests,
        )
        self.history.append({"query": user_query, "intent": intent, "slots": slots, "response": response["answer"]})
        return response if return_structured else response["answer"]
