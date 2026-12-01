"""Feature extraction utilities: TF-IDF, grammar/syntax features, and embeddings."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectPercentile, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

POS_FEATURE_ORDER = ["NOUN", "VERB", "ADJ", "PROPN", "NUM"]


class SyntaxFeatures(BaseEstimator, TransformerMixin):
    """Extract nonnegative per-document syntax and POS density features."""

    def fit(self, X: Sequence[Dict[str, Any]], y: Optional[Any] = None) -> "SyntaxFeatures":
        return self

    def transform(self, X: Sequence[Dict[str, Any]]) -> np.ndarray:
        rows = []
        for row in X:
            syntax = row.get("syntax", {})
            pos = row.get("pos", {})
            rows.append(
                [
                    float(syntax.get("sentence_length", 0.0)),
                    float(syntax.get("dependency_distance", 0.0)),
                    float(syntax.get("passive_rate", 0.0)),
                    float(syntax.get("clause_rate", 0.0)),
                    *[float(pos.get(tag, 0.0)) for tag in POS_FEATURE_ORDER],
                ]
            )
        return np.asarray(rows, dtype=float)


class TextField(BaseEstimator, TransformerMixin):
    """Select a string field (default: lemmatized 'processed') from dict records."""

    def __init__(self, field: str = "processed") -> None:
        self.field = field

    def fit(self, X: Sequence[Dict[str, Any]], y: Optional[Any] = None) -> "TextField":
        return self

    def transform(self, X: Sequence[Dict[str, Any]]) -> List[str]:
        return [str(row.get(self.field, "")) for row in X]


def text_pipeline(
    model: BaseEstimator,
    max_features: int = 10_000,
    ngram_range: tuple[int, int] = (1, 2),
    percentile: int = 100,
) -> Pipeline:
    """Create a leak-safe TF-IDF + chi-squared selection + classifier pipeline."""
    return Pipeline(
        [
            ("text", TextField("processed")),
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                    ngram_range=ngram_range,
                ),
            ),
            ("select", SelectPercentile(chi2, percentile=percentile)),
            ("model", model),
        ]
    )


def hybrid_pipeline(seed: int = 42, c_value: float = 2.0) -> Pipeline:
    """Create the lexical TF-IDF + scaled syntax FeatureUnion pipeline."""
    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "lexical",
                            Pipeline(
                                [
                                    ("text", TextField("processed")),
                                    (
                                        "tfidf",
                                        TfidfVectorizer(
                                            max_features=10_000,
                                            min_df=2,
                                            max_df=0.95,
                                            sublinear_tf=True,
                                        ),
                                    ),
                                ]
                            ),
                        ),
                        (
                            "grammar",
                            Pipeline(
                                [
                                    ("extract", SyntaxFeatures()),
                                    ("scale", StandardScaler(with_mean=False)),
                                ]
                            ),
                        ),
                    ]
                ),
            ),
            ("model", LogisticRegression(max_iter=1500, C=c_value, random_state=seed)),
        ]
    )


class FeatureExtractor:
    """Unified feature engineering manager combining TF-IDF, syntax, and semantic vectors."""

    def __init__(
        self,
        max_features: int = 10_000,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 2,
        max_df: float = 0.95,
    ) -> None:
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=True,
        )
        self.syntax_transformer = SyntaxFeatures()
        self.is_fitted = False

    def fit_tfidf(self, documents: Iterable[str]) -> Any:
        """Fit TF-IDF vocabulary on training texts only and return sparse matrix."""
        matrix = self.vectorizer.fit_transform(list(documents))
        self.is_fitted = True
        return matrix

    def transform_tfidf(self, documents: Iterable[str]) -> Any:
        """Transform texts using already-fitted TF-IDF vocabulary."""
        if not self.is_fitted:
            raise RuntimeError("FeatureExtractor TF-IDF vectorizer must be fitted before transform.")
        return self.vectorizer.transform(list(documents))

    def top_tfidf_terms(self, documents: Sequence[str], top_k: int = 15) -> List[tuple[str, float]]:
        """Return highest mean TF-IDF terms for a subset of documents."""
        if not self.is_fitted:
            matrix = self.fit_tfidf(documents)
        else:
            matrix = self.transform_tfidf(documents)
        scores = np.asarray(matrix.mean(axis=0)).ravel()
        names = self.vectorizer.get_feature_names_out()
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(str(names[i]), float(scores[i])) for i in top_idx if scores[i] > 0]

    def extract_custom_features(self, records: Sequence[Dict[str, Any]]) -> np.ndarray:
        """Extract dense custom linguistic/entity feature vectors per record."""
        base = self.syntax_transformer.transform(records)
        extra = np.array(
            [
                [
                    float(r.get("sentiment", 0.0)),
                    float(len(r.get("entities", []))),
                    float(len(r.get("relations", []))),
                    float(len(r.get("text", ""))),
                ]
                for r in records
            ],
            dtype=float,
        )
        return np.hstack([base, extra])
