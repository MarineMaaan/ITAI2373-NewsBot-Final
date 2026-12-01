"""Named Entity Recognition (standard + custom domain) and entity relationship mapping."""

from __future__ import annotations

import logging
import re
from collections import Counter
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence

from src.data_processing.text_preprocessor import ENTITY_LABELS, clean_text

logger = logging.getLogger(__name__)


class NERExtractor:
    """Extracts standard entities, custom domain entities, syntax roles, and entity graphs."""

    def __init__(
        self,
        nlp: Optional[Any] = None,
        custom_ner: Optional[Any] = None,
        spacy_model: str = "en_core_web_sm",
    ) -> None:
        self.nlp = nlp
        self.custom_ner = custom_ner
        if self.nlp is None:
            try:
                import spacy

                self.nlp = spacy.load(spacy_model)
            except Exception as exc:  # pragma: no cover
                logger.warning("spaCy model unavailable (%s); using heuristic entity patterns.", exc)
                self.nlp = None

    def _heuristic_entities(self, text: str) -> List[Dict[str, Any]]:
        entities: List[Dict[str, Any]] = []
        for match in re.finditer(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b", text):
            entities.append(
                {
                    "text": match.group(),
                    "label": "ORG" if any(k in match.group() for k in ("Corp", "Inc", "Bank", "Studio")) else "PERSON",
                    "start": match.start(),
                    "end": match.end(),
                }
            )
        for match in re.finditer(r"\$\d+(?:,\d{3})*(?:\.\d+)?(?:\s?(?:million|billion|m|bn))?", text, re.I):
            entities.append(
                {"text": match.group(), "label": "MONEY", "start": match.start(), "end": match.end()}
            )
        return entities

    def extract(self, text: str) -> Dict[str, Any]:
        """Extract entities, custom entities, syntactic agent-action-patient triples, and co-occurrence pairs."""
        cleaned = clean_text(text)
        if not cleaned:
            return {"entities": [], "custom_entities": [], "relations": [], "cooccurrences": []}

        entities: List[Dict[str, Any]] = []
        relations: List[Dict[str, Any]] = []
        pairs: Counter = Counter()

        if self.nlp is not None:
            doc = self.nlp(cleaned)
            entities = [
                {
                    "text": e.text,
                    "label": e.label_,
                    "start": e.start_char,
                    "end": e.end_char,
                }
                for e in doc.ents
                if e.label_ in ENTITY_LABELS
            ]
            for verb in doc:
                if verb.pos_ != "VERB":
                    continue
                subjects = [t for t in verb.children if t.dep_ in {"nsubj", "nsubjpass"}]
                objects = [t for t in verb.children if t.dep_ in {"dobj", "obj", "attr"}]
                agents = [
                    c
                    for t in verb.children
                    if t.dep_ == "agent"
                    for c in t.children
                    if c.dep_ == "pobj"
                ]
                passive = any(t.dep_ == "nsubjpass" for t in subjects)
                for subject in subjects:
                    relations.append(
                        {
                            "agent": " ".join(t.text for t in agents) if passive else subject.text,
                            "action": verb.lemma_,
                            "patient": (
                                subject.text if passive else " ".join(t.text for t in objects)
                            ),
                            "negated": any(t.dep_ == "neg" for t in verb.children),
                            "passive": passive,
                        }
                    )
            for sent in doc.sents:
                names = sorted({e.text for e in sent.ents if e.label_ in ENTITY_LABELS})
                pairs.update(combinations(names[:20], 2))
        else:
            entities = self._heuristic_entities(cleaned)
            names = sorted({e["text"] for e in entities})
            pairs.update(combinations(names[:20], 2))

        custom_entities = (
            [
                {"text": e.text, "label": e.label_, "start": e.start_char, "end": e.end_char}
                for e in self.custom_ner(cleaned).ents
            ]
            if self.custom_ner is not None
            else []
        )

        return {
            "entities": entities,
            "custom_entities": custom_entities,
            "relations": relations[:20],
            "cooccurrences": [
                {"source": a, "target": b, "weight": int(c)}
                for (a, b), c in pairs.most_common(30)
            ],
        }

    def build_entity_network(self, records: Sequence[Dict[str, Any]], top_n: int = 30) -> Dict[str, Any]:
        """Build an aggregated entity co-occurrence graph across a corpus."""
        edge_counts: Counter = Counter()
        node_counts: Counter = Counter()
        for rec in records:
            for ent in rec.get("entities", []):
                node_counts[ent["text"]] += 1
            for pair in rec.get("pairs", []):
                key = tuple(sorted((pair["source"], pair["target"])))
                edge_counts[key] += int(pair.get("count", 1))

        top_nodes = {name for name, _ in node_counts.most_common(top_n)}
        nodes = [{"id": name, "count": int(cnt)} for name, cnt in node_counts.most_common(top_n)]
        edges = [
            {"source": a, "target": b, "weight": int(w)}
            for (a, b), w in edge_counts.most_common(100)
            if a in top_nodes or b in top_nodes
        ]
        return {"nodes": nodes, "edges": edges}
