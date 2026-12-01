"""Enhanced multi-level news classification system with confidence and review scoring.

Builds on the midterm CV-selected TF-IDF pipeline (Naive Bayes, Logistic Regression,
Linear SVM, Random Forest) and exposes the unified NewsClassifier API used by the
conversational interface and Flask/Streamlit web frontends.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.analysis.ner_extractor import NERExtractor
from src.analysis.sentiment_analyzer import SentimentAnalyzer
from src.data_processing.feature_extractor import text_pipeline
from src.data_processing.text_preprocessor import TextPreprocessor, clean_text
from src.language_models.summarizer import NewsSummarizer

logger = logging.getLogger(__name__)

SUBCATEGORY_KEYWORDS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "business": {
        "Markets & Banking": ("bank", "shares", "stock", "market", "investor", "economy", "rate"),
        "Corporate & Earnings": ("company", "profit", "revenue", "merger", "ceo", "sales", "firm"),
    },
    "entertainment": {
        "Film & Television": ("film", "movie", "cinema", "actor", "actress", "oscar", "tv", "series"),
        "Music & Live Arts": ("music", "album", "singer", "band", "concert", "festival", "award"),
    },
    "politics": {
        "Elections & Parliament": ("election", "vote", "voter", "parliament", "mp", "party", "campaign"),
        "Policy & Governance": ("government", "minister", "law", "policy", "president", "treaty", "tax"),
    },
    "sport": {
        "Football & League Play": ("football", "goal", "league", "striker", "club", "match", "coach"),
        "Championships & Athletics": ("olympic", "champion", "tournament", "medal", "tennis", "cup", "win"),
    },
    "tech": {
        "Software & AI": ("software", "ai", "data", "security", "cyber", "cloud", "algorithm", "app"),
        "Hardware & Telecom": ("computer", "chip", "processor", "mobile", "phone", "network", "device"),
    },
}


class NewsClassifier:
    """Multi-level news classifier with CV tuning, margin thresholding, and integrated helpers."""

    def __init__(
        self,
        seed: int = 42,
        model_path: Optional[Path] = None,
        spacy_model: str = "en_core_web_sm",
        load_nlp: bool = True,
    ) -> None:
        self.seed = seed
        self.model_path = Path(model_path) if model_path else None
        self.preprocessor = TextPreprocessor(spacy_model=spacy_model, load_models=load_nlp)
        self.sentiment_analyzer = SentimentAnalyzer(sia=self.preprocessor.sia)
        self.ner_extractor = NERExtractor(nlp=self.preprocessor.nlp)
        self.summarizer = NewsSummarizer()

        self.fitted_models: Dict[str, Any] = {}
        self.selected_model_name: Optional[str] = None
        self.model: Optional[Any] = None
        self.review_threshold: float = 0.5
        self.cv_results: Optional[pd.DataFrame] = None

        if self.model_path and self.model_path.exists():
            self.load(self.model_path)

    def fit(
        self,
        df: pd.DataFrame,
        splits: Tuple[np.ndarray, np.ndarray, np.ndarray],
        n_splits: int = 3,
    ) -> Dict[str, Any]:
        """Tune candidate classifiers via training CV and calibrate validation review threshold."""
        train_idx, val_idx, test_idx = splits
        records = df.to_dict("records")
        X_train = [records[i] for i in train_idx]
        y_train = df.iloc[train_idx]["category"].to_numpy()

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
        candidates = {
            "Naive Bayes": (
                text_pipeline(MultinomialNB()),
                {"model__alpha": [0.5, 1.0]},
            ),
            "Logistic Regression": (
                text_pipeline(LogisticRegression(max_iter=1500, random_state=self.seed)),
                {"model__C": [1.0, 2.0]},
            ),
            "Linear SVM": (
                text_pipeline(LinearSVC(random_state=self.seed)),
                {"model__C": [0.5, 1.0]},
            ),
            "Random Forest": (
                text_pipeline(RandomForestClassifier(n_estimators=150, random_state=self.seed)),
                {"model__max_depth": [None, 30]},
            ),
        }

        fitted: Dict[str, Any] = {}
        cv_rows: List[Dict[str, Any]] = []
        for name, (pipe, params) in candidates.items():
            grid_params = dict(params)
            grid_params.update(
                {"tfidf__ngram_range": [(1, 1), (1, 2)], "select__percentile": [75, 100]}
            )
            start = time.perf_counter()
            search = GridSearchCV(
                pipe, grid_params, scoring="f1_macro", cv=cv, n_jobs=1, error_score="raise"
            )
            search.fit(X_train, y_train)
            fitted[name] = search.best_estimator_
            cv_rows.append(
                {
                    "model": name,
                    "cv_macro_f1": float(search.best_score_),
                    "cv_std": float(search.cv_results_["std_test_score"][search.best_index_]),
                    "seconds": float(time.perf_counter() - start),
                    "parameters": str(search.best_params_),
                }
            )
            logger.info("%s CV macro-F1=%.4f", name, search.best_score_)

        self.cv_results = pd.DataFrame(cv_rows).sort_values("cv_macro_f1", ascending=False)
        self.fitted_models = fitted
        self.selected_model_name = str(self.cv_results.iloc[0]["model"])
        self.model = fitted[self.selected_model_name]
        self.review_threshold = self._calibrate_threshold(df, val_idx, self.model)

        test_metrics, reports, predictions = self.evaluate_splits(df, test_idx)
        return {
            "selected_model": self.selected_model_name,
            "cv_results": self.cv_results,
            "test_metrics": test_metrics,
            "classification_reports": reports,
            "predictions": predictions,
            "review_threshold": self.review_threshold,
        }

    @staticmethod
    def _score_matrix(model: Any, records: Sequence[Dict[str, Any]]) -> np.ndarray:
        if hasattr(model, "predict_proba"):
            return np.asarray(model.predict_proba(records), dtype=float)
        if hasattr(model, "decision_function"):
            raw = np.asarray(model.decision_function(records), dtype=float)
            exp = np.exp(raw - np.max(raw, axis=1, keepdims=True))
            return exp / np.sum(exp, axis=1, keepdims=True)
        raise AttributeError("Model exposes neither predict_proba nor decision_function.")

    def _calibrate_threshold(
        self, df: pd.DataFrame, val_idx: np.ndarray, model: Any, quantile: float = 0.20
    ) -> float:
        X_val = df.iloc[val_idx].to_dict("records")
        if hasattr(model, "decision_function"):
            scores = np.asarray(model.decision_function(X_val), dtype=float)
        else:
            scores = np.asarray(model.predict_proba(X_val), dtype=float)
        ordered = np.sort(scores, axis=1)
        margins = ordered[:, -1] - ordered[:, -2]
        return float(np.quantile(margins, quantile))

    def evaluate_splits(
        self, df: pd.DataFrame, test_idx: np.ndarray
    ) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, np.ndarray]]:
        """Score all fitted models against the held-out test indices."""
        X_test = df.iloc[test_idx].to_dict("records")
        y_test = df.iloc[test_idx]["category"].to_numpy()
        rows, reports, predictions = [], {}, {}
        for name, mdl in self.fitted_models.items():
            pred = mdl.predict(X_test)
            rows.append(
                {
                    "model": name,
                    "accuracy": float(accuracy_score(y_test, pred)),
                    "macro_f1": float(f1_score(y_test, pred, average="macro")),
                    "weighted_f1": float(f1_score(y_test, pred, average="weighted")),
                }
            )
            reports[name] = classification_report(
                y_test, pred, output_dict=True, zero_division=0
            )
            predictions[name] = pred
        return pd.DataFrame(rows), reports, predictions

    def _infer_subcategory(self, text: str, primary_category: str) -> str:
        lower = text.lower()
        submap = SUBCATEGORY_KEYWORDS.get(primary_category, {})
        best_sub = "General Coverage"
        best_hits = 0
        for sub_name, keywords in submap.items():
            hits = sum(kw in lower for kw in keywords)
            if hits > best_hits:
                best_hits = hits
                best_sub = sub_name
        return best_sub

    def _lexicon_fallback_predict(self, text: str) -> Dict[str, Any]:
        """Deterministic zero-config keyword classifier used prior to corpus fitting."""
        lower = text.lower()
        scores: Dict[str, float] = {}
        for cat, submap in SUBCATEGORY_KEYWORDS.items():
            kws = {w for words in submap.values() for w in words}
            scores[cat] = float(sum(1 for kw in kws if kw in lower)) + 0.1
        total = sum(scores.values())
        probs = {k: v / total for k, v in scores.items()}
        ranked = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        top_cat, top_prob = ranked[0]
        margin = float(top_prob - ranked[1][1])
        return {
            "category": top_cat,
            "subcategory": self._infer_subcategory(text, top_cat),
            "confidence": round(float(top_prob), 4),
            "margin": round(margin, 4),
            "review_required": bool(margin < 0.08),
            "probabilities": {k: round(v, 4) for k, v in probs.items()},
            "model_used": "lexicon-bootstrap (fit corpus for trained SVM/LR)",
        }

    def predict(self, article_text: str) -> Dict[str, Any]:
        """Predict primary category, subcategory, confidence, and review status."""
        cleaned = clean_text(article_text)
        if len(cleaned.split()) < 4:
            raise ValueError("Please provide at least four words of article text.")

        if self.model is None:
            return self._lexicon_fallback_predict(cleaned)

        record = self.preprocessor.extract_features(cleaned)
        if not record["processed"]:
            return self._lexicon_fallback_predict(cleaned)

        pred = str(self.model.predict([record])[0])
        probs_vec = self._score_matrix(self.model, [record])[0]
        classes = list(self.model.classes_)
        probs = {str(c): round(float(p), 4) for c, p in zip(classes, probs_vec)}
        if hasattr(self.model, "decision_function"):
            raw = np.sort(np.asarray(self.model.decision_function([record])[0], dtype=float))
            margin = float(raw[-1] - raw[-2])
        else:
            sorted_p = np.sort(probs_vec)
            margin = float(sorted_p[-1] - sorted_p[-2])

        return {
            "category": pred,
            "subcategory": self._infer_subcategory(cleaned, pred),
            "confidence": round(float(np.max(probs_vec)), 4),
            "margin": round(margin, 4),
            "review_required": bool(margin < self.review_threshold),
            "probabilities": probs,
            "model_used": self.selected_model_name or "trained-pipeline",
        }

    def get_sentiment(self, article_text: str) -> Dict[str, Any]:
        """Analyze overall sentiment, emotion cues, and sentence-level tone."""
        return self.sentiment_analyzer.analyze(article_text)

    def extract_entities(self, article_text: str) -> Dict[str, Any]:
        """Extract standard/custom entities and dependency relations."""
        return self.ner_extractor.extract(article_text)

    def summarize(self, article_text: str, num_sentences: int = 3) -> Dict[str, Any]:
        """Generate concise extractive or transformer summary for an article."""
        return self.summarizer.summarize(article_text, num_sentences=num_sentences)

    def save(self, path: Path) -> None:
        """Persist trained classifier bundle (never load untrusted joblib files)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "selected_model_name": self.selected_model_name,
                "review_threshold": self.review_threshold,
            },
            path,
        )

    def load(self, path: Path) -> None:
        """Load persisted classifier bundle from local models directory."""
        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.selected_model_name = bundle.get("selected_model_name")
        self.review_threshold = float(bundle.get("review_threshold", 0.5))
