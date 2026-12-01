"""Semantic embeddings, cosine similarity search, and query expansion."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from src.data_processing.text_preprocessor import clean_text

logger = logging.getLogger(__name__)


class SemanticEmbedder:
    """Computes semantic document vectors with SentenceTransformers or TF-IDF+SVD fallback."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_sentence_transformers: bool = False,
        svd_components: int = 128,
        seed: int = 42,
    ) -> None:
        self.model_name = model_name
        self.use_sentence_transformers = use_sentence_transformers
        self.svd_components = svd_components
        self.seed = seed

        self._st_model: Optional[Any] = None
        self.vectorizer = TfidfVectorizer(max_features=8_000, stop_words="english", sublinear_tf=True)
        self.svd: Optional[TruncatedSVD] = None
        self.corpus_texts: List[str] = []
        self.corpus_metadata: List[Dict[str, Any]] = []
        self.corpus_embeddings: Optional[np.ndarray] = None

    def _load_st(self) -> Optional[Any]:
        if not self.use_sentence_transformers:
            return None
        if self._st_model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(self.model_name)
            except Exception as exc:  # pragma: no cover
                logger.warning("SentenceTransformer unavailable (%s); using LSA embeddings.", exc)
                self.use_sentence_transformers = False
                return None
        return self._st_model

    def fit_index(
        self,
        documents: Sequence[str],
        metadata: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> np.ndarray:
        """Fit embedding space and build in-memory semantic search index."""
        cleaned = [clean_text(d) for d in documents]
        if not cleaned:
            raise ValueError("Cannot build semantic index from empty documents.")
        self.corpus_texts = cleaned
        self.corpus_metadata = (
            list(metadata) if metadata is not None else [{"doc_id": i} for i in range(len(cleaned))]
        )

        st = self._load_st()
        if st is not None:
            vecs = st.encode(cleaned, normalize_embeddings=True)
            self.corpus_embeddings = np.asarray(vecs, dtype=float)
            return self.corpus_embeddings

        tfidf = self.vectorizer.fit_transform(cleaned)
        n_comp = min(self.svd_components, max(2, min(tfidf.shape) - 1))
        if n_comp >= 2:
            self.svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
            dense = self.svd.fit_transform(tfidf)
        else:
            self.svd = None
            dense = tfidf.toarray()
        self.corpus_embeddings = normalize(dense)
        return self.corpus_embeddings

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode new texts into the fitted semantic vector space."""
        cleaned = [clean_text(t) for t in texts]
        st = self._load_st()
        if st is not None:
            return np.asarray(st.encode(cleaned, normalize_embeddings=True), dtype=float)
        if not hasattr(self.vectorizer, "vocabulary_"):
            raise RuntimeError("SemanticEmbedder must be fitted with fit_index() before encode().")
        tfidf = self.vectorizer.transform(cleaned)
        dense = self.svd.transform(tfidf) if self.svd is not None else tfidf.toarray()
        return normalize(dense)

    def expand_query(self, query: str, top_k_terms: int = 5) -> Dict[str, Any]:
        """Expand query using nearest corpus terms in the semantic TF-IDF space."""
        cleaned = clean_text(query)
        if not self.corpus_texts or not hasattr(self.vectorizer, "vocabulary_"):
            return {"original_query": cleaned, "expanded_terms": [], "expanded_query": cleaned}

        q_vec = self.encode([cleaned])
        sims = cosine_similarity(q_vec, self.corpus_embeddings)[0]
        top_docs = np.argsort(sims)[::-1][:5]
        pseudo_doc = " ".join(self.corpus_texts[i] for i in top_docs)
        tfidf_vec = self.vectorizer.transform([pseudo_doc]).toarray().ravel()
        names = self.vectorizer.get_feature_names_out()
        query_words = set(cleaned.lower().split())
        candidates: List[Tuple[str, float]] = [
            (str(names[i]), float(tfidf_vec[i]))
            for i in np.argsort(tfidf_vec)[::-1]
            if tfidf_vec[i] > 0 and str(names[i]) not in query_words
        ][:top_k_terms]
        expanded_terms = [w for w, _ in candidates]
        return {
            "original_query": cleaned,
            "expanded_terms": expanded_terms,
            "expanded_query": (cleaned + " " + " ".join(expanded_terms)).strip(),
        }

    def search_similar(self, query: str, top_k: int = 5, expand: bool = True) -> List[Dict[str, Any]]:
        """Retrieve top-k semantically similar articles from the fitted corpus index."""
        if self.corpus_embeddings is None:
            raise RuntimeError("SemanticEmbedder index is empty; call fit_index() first.")
        expansion = self.expand_query(query) if expand else {"expanded_query": clean_text(query), "expanded_terms": []}
        q_vec = self.encode([expansion["expanded_query"]])
        sims = cosine_similarity(q_vec, self.corpus_embeddings)[0]
        ranked = np.argsort(sims)[::-1][:top_k]
        results: List[Dict[str, Any]] = []
        for idx in ranked:
            meta = dict(self.corpus_metadata[idx])
            results.append(
                {
                    "doc_index": int(idx),
                    "similarity": round(float(sims[idx]), 4),
                    "snippet": self.corpus_texts[idx][:260],
                    "expanded_terms": expansion["expanded_terms"],
                    "metadata": meta,
                }
            )
        return results
