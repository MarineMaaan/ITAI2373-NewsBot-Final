"""Enhanced text preprocessing carried forward from NewsBot Midterm.

Preserves original normalized text for NER, POS tagging, syntax parsing, and
sentiment analysis while extracting lemmatized content tokens for lexical
classification and topic modeling.
"""

from __future__ import annotations

import html
import logging
import re
import unicodedata
from collections import Counter
from itertools import combinations
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ENTITY_LABELS = {"PERSON", "ORG", "GPE", "DATE", "MONEY"}
EMOTIONS: Dict[str, set[str]] = {
    "joy": {"win", "victory", "celebrate", "happy", "success", "delight", "proud", "gain", "rise"},
    "fear": {"fear", "threat", "risk", "danger", "worry", "crisis", "terror", "concern", "warn"},
    "anger": {"anger", "angry", "protest", "outrage", "furious", "dispute", "clash", "criticize"},
    "sadness": {"death", "die", "loss", "sad", "tragedy", "grief", "mourn", "decline", "fail"},
}

STOP_WORDS_FALLBACK = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "for", "from", "had", "has", "have", "he", "her", "his", "if", "in", "into",
    "is", "it", "its", "of", "on", "or", "she", "that", "the", "their", "them",
    "they", "this", "to", "was", "were", "will", "with",
}


def clean_text(value: Any) -> str:
    """Normalize markup, HTML entities, Unicode, and URLs without destroying case or numbers."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = unicodedata.normalize("NFKC", html.unescape(str(value)))
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+|\b\S+@\S+\.\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _fallback_lemmatize(text: str) -> List[str]:
    """Regex tokenizer/stopword filter used when spaCy models are unavailable."""
    tokens = re.findall(r"[a-zA-Z]{2,}", text.lower())
    return [tok for tok in tokens if tok not in STOP_WORDS_FALLBACK]


def _fallback_sentiment_compound(text: str) -> float:
    """Lexicon fallback when NLTK VADER data is not downloaded locally."""
    pos_words = EMOTIONS["joy"] | {"good", "great", "strong", "positive", "record", "growth"}
    neg_words = EMOTIONS["fear"] | EMOTIONS["anger"] | EMOTIONS["sadness"] | {
        "bad", "weak", "drop", "cut", "lawsuit", "crash", "fraud"
    }
    words = re.findall(r"[a-z]+", text.lower())
    if not words:
        return 0.0
    pos = sum(w in pos_words for w in words)
    neg = sum(w in neg_words for w in words)
    raw = (pos - neg) / max(1.0, (pos + neg) ** 0.5 + 2.0)
    return float(max(-1.0, min(1.0, raw)))


def doc_features(doc: Any, sia: Optional[Any] = None) -> Dict[str, Any]:
    """Extract lexical lemmas, POS proportions, syntax metrics, tone, entities, and relations."""
    if isinstance(doc, str):
        cleaned = clean_text(doc)
        lemmas = _fallback_lemmatize(cleaned)
        words = cleaned.split()
        compound = sia.polarity_scores(cleaned)["compound"] if sia else _fallback_sentiment_compound(cleaned)
        emotion = {
            k: sum(w.lower().strip(".,!?;:") in vocab for w in words)
            for k, vocab in EMOTIONS.items()
        }
        dominant = max(emotion, key=emotion.get) if max(emotion.values()) else "unmarked"
        return {
            "processed": " ".join(lemmas),
            "pos": {"NOUN": 0.35, "VERB": 0.20, "ADJ": 0.12, "PROPN": 0.05, "NUM": 0.03},
            "patterns": {},
            "syntax": {
                "sentence_length": float(len(words) / max(1, cleaned.count(".") + 1)),
                "dependency_distance": 2.5,
                "passive_rate": 0.0,
                "clause_rate": 0.0,
            },
            "sentiment": float(compound),
            "sentiment_label": (
                "positive" if compound >= 0.05 else "negative" if compound <= -0.05 else "neutral"
            ),
            "emotions": emotion,
            "emotion": dominant,
            "entities": [],
            "relations": [],
            "pairs": [],
        }

    tokens = [t for t in doc if not t.is_space and not t.is_punct]
    n = max(1, len(tokens))
    lemmas = [
        t.lemma_.lower()
        for t in tokens
        if t.is_alpha and not t.is_stop and len(t.lemma_) > 1
    ]
    pos = Counter(t.pos_ for t in tokens)
    emotion = {
        k: sum(t.lemma_.lower() in words for t in tokens)
        for k, words in EMOTIONS.items()
    }
    dominant = max(emotion, key=emotion.get) if max(emotion.values()) else "unmarked"
    compound = (
        sia.polarity_scores(doc.text)["compound"]
        if sia is not None
        else _fallback_sentiment_compound(doc.text)
    )
    sents = list(doc.sents) if doc.has_annotation("SENT_START") else [doc]
    syntax = {
        "sentence_length": float(len(tokens) / max(1, len(sents))),
        "dependency_distance": float(
            np.mean([abs(t.i - t.head.i) for t in tokens]) if tokens else 0.0
        ),
        "passive_rate": float(sum(t.dep_ in {"auxpass", "nsubjpass"} for t in tokens) / n),
        "clause_rate": float(
            sum(t.dep_ in {"ccomp", "xcomp", "advcl", "relcl"} for t in tokens) / n
        ),
    }

    relations: List[Dict[str, Any]] = []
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

    entities = [
        {"text": e.text, "label": e.label_, "start": e.start_char, "end": e.end_char}
        for e in getattr(doc, "ents", ())
        if e.label_ in ENTITY_LABELS
    ]
    pairs: Counter = Counter()
    for sentence in sents:
        names = sorted(
            {
                e.text.casefold()
                for e in getattr(sentence, "ents", ())
                if e.label_ in ENTITY_LABELS
            }
        )
        pairs.update(combinations(names[:20], 2))

    return {
        "processed": " ".join(lemmas),
        "pos": {k: v / n for k, v in pos.items()},
        "patterns": dict(
            Counter(f"{a.pos_}-{b.pos_}" for a, b in zip(tokens, tokens[1:])).most_common(8)
        ),
        "syntax": syntax,
        "sentiment": float(compound),
        "sentiment_label": (
            "positive" if compound >= 0.05 else "negative" if compound <= -0.05 else "neutral"
        ),
        "emotions": emotion,
        "emotion": dominant,
        "entities": entities,
        "relations": relations[:20],
        "pairs": [
            {"source": a, "target": b, "count": int(c)} for (a, b), c in pairs.items()
        ],
    }


def enrich_dataframe(
    df: pd.DataFrame,
    nlp: Optional[Any] = None,
    sia: Optional[Any] = None,
    max_chars: int = 100_000,
    batch_size: int = 24,
) -> pd.DataFrame:
    """Enrich a validated DataFrame with linguistic, tone, and entity features."""
    if df.empty:
        raise ValueError("Cannot enrich an empty DataFrame.")
    if df["text"].str.len().max() > max_chars:
        raise ValueError(f"Article exceeds the {max_chars:,}-character resource limit.")

    if nlp is not None:
        features = [doc_features(doc, sia) for doc in nlp.pipe(df["text"], batch_size=batch_size)]
    else:
        features = [doc_features(text, sia) for text in df["text"]]

    result = df.copy()
    for key in features[0]:
        result[key] = [f[key] for f in features]
    return result


class TextPreprocessor:
    """Stateful preprocessing facade supporting single-document and batch pipelines."""

    def __init__(self, spacy_model: str = "en_core_web_sm", load_models: bool = True) -> None:
        self.spacy_model = spacy_model
        self.nlp: Optional[Any] = None
        self.sia: Optional[Any] = None
        if load_models:
            self._init_backends()

    def _init_backends(self) -> None:
        try:
            import spacy

            self.nlp = spacy.load(self.spacy_model)
        except Exception as exc:  # pragma: no cover - environment dependent
            logger.warning("spaCy model '%s' unavailable (%s); using regex fallback.", self.spacy_model, exc)
            self.nlp = None

        try:
            from nltk.sentiment import SentimentIntensityAnalyzer

            self.sia = SentimentIntensityAnalyzer()
        except Exception as exc:  # pragma: no cover - environment dependent
            logger.warning("VADER lexicon unavailable (%s); using heuristic lexicon.", exc)
            self.sia = None

    def clean(self, text: Any) -> str:
        """Clean raw article string."""
        return clean_text(text)

    def extract_features(self, text: str) -> Dict[str, Any]:
        """Return clean text plus full linguistic/tone/entity feature record."""
        cleaned = self.clean(text)
        if not cleaned:
            raise ValueError("Input text is empty after cleaning.")
        doc_or_str = self.nlp(cleaned) if self.nlp is not None else cleaned
        features = doc_features(doc_or_str, self.sia)
        features["text"] = cleaned
        return features

    def preprocess_corpus(self, texts: Iterable[str]) -> List[Dict[str, Any]]:
        """Batch-extract records for a sequence of texts."""
        cleaned_texts = [self.clean(t) for t in texts]
        if self.nlp is not None:
            docs = list(self.nlp.pipe(cleaned_texts, batch_size=24))
            return [
                {**doc_features(doc, self.sia), "text": txt}
                for doc, txt in zip(docs, cleaned_texts)
            ]
        return [{**doc_features(txt, self.sia), "text": txt} for txt in cleaned_texts]

    def get_tokens(self, text: str) -> List[str]:
        """Return lemmatized content tokens for classification or topic modeling."""
        return self.extract_features(text)["processed"].split()

    def token_statistics(self, records: Sequence[Dict[str, Any]]) -> Dict[str, float]:
        """Compute summary corpus token statistics for exploratory diagnostics."""
        lengths = [len(r.get("processed", "").split()) for r in records]
        raw_lengths = [len(r.get("text", "").split()) for r in records]
        vocab = {tok for r in records for tok in r.get("processed", "").split()}
        return {
            "num_documents": float(len(records)),
            "mean_raw_words": float(np.mean(raw_lengths)) if raw_lengths else 0.0,
            "mean_content_lemmas": float(np.mean(lengths)) if lengths else 0.0,
            "vocabulary_size": float(len(vocab)),
        }
