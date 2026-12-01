"""Topic modeling and content discovery using LDA and NMF.

Implements the TopicModeler specification from the NewsBot 2.0 architecture,
supporting topic discovery, topic evolution over time/batches, interactive
visualization, and document clustering on topic distributions.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.data_processing.text_preprocessor import clean_text

logger = logging.getLogger(__name__)


class TopicModeler:
    """Discover latent themes with LDA or NMF, track evolution, and cluster articles."""

    def __init__(self, n_topics: int = 10, method: str = "lda", seed: int = 42) -> None:
        method_norm = method.lower().strip()
        if method_norm not in {"lda", "nmf"}:
            raise ValueError(f"Unsupported topic modeling method '{method}'. Use 'lda' or 'nmf'.")
        self.n_topics = int(n_topics)
        self.method = method_norm
        self.seed = seed
        self.model: Optional[Any] = None
        self.vectorizer: Optional[Any] = None
        self.feature_names: Optional[np.ndarray] = None
        self.doc_topic_matrix: Optional[np.ndarray] = None
        self.cluster_model: Optional[KMeans] = None

    def fit_transform(self, documents: Sequence[str]) -> np.ndarray:
        """Train topic model (LDA or NMF) on documents and return document-topic matrix."""
        docs = [clean_text(d) for d in documents if clean_text(d)]
        if not docs:
            raise ValueError("Cannot fit topic model on an empty document collection.")

        effective_topics = min(self.n_topics, max(2, len(docs)))
        min_df = 2 if len(docs) >= 10 else 1

        if self.method == "lda":
            self.vectorizer = CountVectorizer(
                max_features=5_000,
                min_df=min_df,
                max_df=0.95,
                stop_words="english",
            )
            dtm = self.vectorizer.fit_transform(docs)
            self.model = LatentDirichletAllocation(
                n_components=effective_topics,
                learning_method="online",
                random_state=self.seed,
                max_iter=20,
            )
            self.doc_topic_matrix = self.model.fit_transform(dtm)
        else:
            self.vectorizer = TfidfVectorizer(
                max_features=5_000,
                min_df=min_df,
                max_df=0.95,
                stop_words="english",
                sublinear_tf=True,
            )
            tfidf = self.vectorizer.fit_transform(docs)
            self.model = NMF(
                n_components=effective_topics,
                init="nndsvda",
                random_state=self.seed,
                max_iter=300,
            )
            raw_w = self.model.fit_transform(tfidf)
            row_sums = np.maximum(raw_w.sum(axis=1, keepdims=True), 1e-12)
            self.doc_topic_matrix = raw_w / row_sums

        self.feature_names = self.vectorizer.get_feature_names_out()
        self.n_topics = effective_topics
        return self.doc_topic_matrix

    def transform(self, documents: Sequence[str]) -> np.ndarray:
        """Infer normalized topic distributions for unseen documents."""
        if self.model is None or self.vectorizer is None:
            raise RuntimeError("TopicModeler must be fitted before transform().")
        docs = [clean_text(d) for d in documents]
        mat = self.vectorizer.transform(docs)
        dist = self.model.transform(mat)
        row_sums = np.maximum(dist.sum(axis=1, keepdims=True), 1e-12)
        return dist / row_sums

    def get_topic_words(self, topic_id: int, n_words: int = 10) -> List[Tuple[str, float]]:
        """Get top weighted terms for a specific topic index."""
        if self.model is None or self.feature_names is None:
            raise RuntimeError("TopicModeler must be fitted before calling get_topic_words().")
        if topic_id < 0 or topic_id >= self.model.components_.shape[0]:
            raise IndexError(f"topic_id {topic_id} out of bounds for {self.n_topics} topics.")
        weights = self.model.components_[topic_id]
        top_idx = np.argsort(weights)[::-1][:n_words]
        return [(str(self.feature_names[i]), round(float(weights[i]), 4)) for i in top_idx]

    def get_all_topics(self, n_words: int = 10) -> Dict[int, List[Tuple[str, float]]]:
        """Return top words for every discovered topic."""
        if self.model is None:
            return {}
        return {
            tid: self.get_topic_words(tid, n_words=n_words)
            for tid in range(self.model.components_.shape[0])
        }

    def get_article_topics(self, article_text: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Return dominant topics and keywords for a single article (Flask/UI helper)."""
        cleaned = clean_text(article_text)
        if not cleaned:
            return []
        if self.model is None or self.vectorizer is None:
            tokens = [w.lower() for w in cleaned.split() if len(w) > 4]
            top_terms = pd.Series(tokens).value_counts().head(5).index.tolist() if tokens else []
            return [
                {
                    "topic_id": 0,
                    "weight": 1.0,
                    "keywords": top_terms,
                    "note": "Bootstrap summary (fit corpus for multi-topic LDA/NMF).",
                }
            ]

        dist = self.transform([cleaned])[0]
        ranked = np.argsort(dist)[::-1][:top_k]
        return [
            {
                "topic_id": int(tid),
                "weight": round(float(dist[tid]), 4),
                "keywords": [w for w, _ in self.get_topic_words(int(tid), n_words=6)],
            }
            for tid in ranked
        ]

    def track_topic_evolution(
        self,
        doc_topics: Optional[np.ndarray] = None,
        periods: Optional[Sequence[Any]] = None,
        n_bins: int = 6,
    ) -> pd.DataFrame:
        """Compute mean topic prevalence across chronological bins or timestamps."""
        matrix = doc_topics if doc_topics is not None else self.doc_topic_matrix
        if matrix is None:
            raise RuntimeError("No document-topic matrix available.")
        n_docs = matrix.shape[0]
        if periods is None:
            bin_size = max(1, int(np.ceil(n_docs / max(1, n_bins))))
            periods = [f"Batch-{i // bin_size + 1}" for i in range(n_docs)]
        df = pd.DataFrame(matrix, columns=[f"Topic_{i}" for i in range(matrix.shape[1])])
        df["period"] = list(periods)
        return df.groupby("period", sort=False).mean().reset_index()

    def cluster_articles(
        self, doc_topics: Optional[np.ndarray] = None, n_clusters: int = 5
    ) -> np.ndarray:
        """Group articles into semantic clusters using KMeans on topic distributions."""
        matrix = doc_topics if doc_topics is not None else self.doc_topic_matrix
        if matrix is None:
            raise RuntimeError("Fit topic model before clustering articles.")
        k = min(n_clusters, len(matrix))
        self.cluster_model = KMeans(n_clusters=k, random_state=self.seed, n_init="auto")
        return self.cluster_model.fit_predict(matrix)

    def visualize_topics(self) -> Dict[str, Any]:
        """Create interactive topic visualization payload (Plotly figure + pyLDAvis HTML when available)."""
        if self.model is None or self.feature_names is None:
            raise RuntimeError("TopicModeler must be fitted before calling visualize_topics().")

        rows = []
        for tid in range(self.n_topics):
            words = self.get_topic_words(tid, n_words=8)
            prevalence = (
                float(self.doc_topic_matrix[:, tid].mean())
                if self.doc_topic_matrix is not None
                else 0.0
            )
            rows.append(
                {
                    "topic_id": tid,
                    "label": f"Topic {tid}: " + ", ".join(w for w, _ in words[:4]),
                    "prevalence": round(prevalence, 4),
                    "top_words": [{"word": w, "weight": wt} for w, wt in words],
                }
            )

        plotly_fig = None
        try:
            import plotly.express as px

            vis_df = pd.DataFrame(rows)
            plotly_fig = px.bar(
                vis_df,
                x="prevalence",
                y="label",
                orientation="h",
                title=f"Discovered Topics ({self.method.upper()})",
            )
        except Exception as exc:  # pragma: no cover
            logger.debug("Plotly unavailable for topic visualization: %s", exc)

        return {"method": self.method, "topics": rows, "plotly_figure": plotly_fig}
