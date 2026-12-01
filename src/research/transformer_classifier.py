"""Research extension: Transformer (BERT/RoBERTa) fine-tuning and Few-Shot learning."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

from src.data_processing.text_preprocessor import clean_text

logger = logging.getLogger(__name__)


class TransformerNewsClassifier:
    """Fine-tunes BERT/RoBERTa/DistilBERT for news classification with CPU/offline fallback."""

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_labels: int = 5,
        use_transformers: bool = False,
        seed: int = 42,
    ) -> None:
        self.model_name = model_name
        self.num_labels = num_labels
        self.use_transformers = use_transformers
        self.seed = seed

        self.label2id: Dict[str, int] = {}
        self.id2label: Dict[int, str] = {}
        self._hf_model: Optional[Any] = None
        self._tokenizer: Optional[Any] = None
        self._fallback_vec = TfidfVectorizer(max_features=12_000, ngram_range=(1, 2), sublinear_tf=True)
        self._fallback_clf = LogisticRegression(max_iter=1500, C=2.0, random_state=seed)
        self.is_fitted = False

    def fit(
        self,
        texts: Sequence[str],
        labels: Sequence[str],
        epochs: int = 2,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
    ) -> Dict[str, Any]:
        """Fine-tune HuggingFace sequence classifier when enabled, else fit subword-like n-gram surrogate."""
        cleaned = [clean_text(t) for t in texts]
        unique_labels = sorted(set(labels))
        self.label2id = {lbl: idx for idx, lbl in enumerate(unique_labels)}
        self.id2label = {idx: lbl for lbl, idx in self.label2id.items()}

        if self.use_transformers:
            try:
                import torch
                from torch.utils.data import DataLoader, Dataset
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                torch.manual_seed(self.seed)
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._hf_model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name,
                    num_labels=len(unique_labels),
                    id2label=self.id2label,
                    label2id=self.label2id,
                )
                enc = self._tokenizer(cleaned, truncation=True, padding=True, max_length=256, return_tensors="pt")
                y_tensor = torch.tensor([self.label2id[y] for y in labels], dtype=torch.long)

                class _TextDataset(Dataset):
                    def __len__(self) -> int:
                        return len(y_tensor)

                    def __getitem__(self, i: int) -> Dict[str, Any]:
                        return {
                            "input_ids": enc["input_ids"][i],
                            "attention_mask": enc["attention_mask"][i],
                            "labels": y_tensor[i],
                        }

                loader = DataLoader(_TextDataset(), batch_size=batch_size, shuffle=True)
                optimizer = torch.optim.AdamW(self._hf_model.parameters(), lr=learning_rate)
                self._hf_model.train()
                losses: List[float] = []
                for _ in range(epochs):
                    for batch in loader:
                        optimizer.zero_grad()
                        out = self._hf_model(**batch)
                        out.loss.backward()
                        optimizer.step()
                        losses.append(float(out.loss.detach().cpu()))
                self._hf_model.eval()
                self.is_fitted = True
                return {
                    "backend": f"transformers:{self.model_name}",
                    "epochs": epochs,
                    "final_loss": float(losses[-1]) if losses else 0.0,
                }
            except Exception as exc:  # pragma: no cover
                logger.warning("Transformer fine-tuning unavailable (%s); fitting surrogate.", exc)
                self._hf_model = None

        X = self._fallback_vec.fit_transform(cleaned)
        y = np.array([self.label2id[y] for y in labels])
        self._fallback_clf.fit(X, y)
        self.is_fitted = True
        return {"backend": "tfidf-char-word-surrogate", "epochs": 1, "samples": len(cleaned)}

    def predict(self, texts: Sequence[str]) -> List[Dict[str, Any]]:
        """Predict labels and confidence probabilities for input texts."""
        if not self.is_fitted:
            raise RuntimeError("TransformerNewsClassifier must be fitted before predict().")
        cleaned = [clean_text(t) for t in texts]

        if self._hf_model is not None and self._tokenizer is not None:
            import torch

            enc = self._tokenizer(cleaned, truncation=True, padding=True, max_length=256, return_tensors="pt")
            with torch.no_grad():
                logits = self._hf_model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
        else:
            X = self._fallback_vec.transform(cleaned)
            probs = self._fallback_clf.predict_proba(X)

        results: List[Dict[str, Any]] = []
        for row in probs:
            best_idx = int(np.argmax(row))
            results.append(
                {
                    "label": self.id2label[best_idx],
                    "confidence": round(float(row[best_idx]), 4),
                }
            )
        return results


class FewShotClassifier:
    """Prototype-based few-shot & zero-shot classifier for emerging news categories."""

    def __init__(self, embedder: Optional[Any] = None) -> None:
        self.embedder = embedder
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.class_prototypes: Dict[str, np.ndarray] = {}
        self.support_texts: List[str] = []

    def fit_support_set(self, support_examples: Dict[str, Sequence[str]]) -> Dict[str, int]:
        """Compute normalized centroid prototype vectors from 1-5 examples per new category."""
        if not support_examples:
            raise ValueError("Support set cannot be empty.")
        all_texts: List[str] = []
        label_spans: List[tuple[str, int, int]] = []
        for label, examples in support_examples.items():
            cleaned = [clean_text(ex) for ex in examples if clean_text(ex)]
            if not cleaned:
                continue
            start = len(all_texts)
            all_texts.extend(cleaned)
            label_spans.append((label, start, len(all_texts)))

        if not all_texts:
            raise ValueError("No non-empty support examples provided.")

        self.support_texts = all_texts
        if self.embedder is not None and getattr(self.embedder, "corpus_embeddings", None) is not None:
            vecs = self.embedder.encode(all_texts)
        else:
            vecs = self.vectorizer.fit_transform(all_texts).toarray()

        self.class_prototypes = {}
        for label, start, end in label_spans:
            centroid = np.mean(vecs[start:end], axis=0)
            norm = np.linalg.norm(centroid)
            self.class_prototypes[label] = centroid / max(1e-12, norm)
        return {lbl: end - start for lbl, start, end in label_spans}

    def predict(self, texts: Sequence[str]) -> List[Dict[str, Any]]:
        """Assign unseen articles to nearest few-shot prototype using cosine similarity."""
        if not self.class_prototypes:
            raise RuntimeError("Call fit_support_set() before predict().")
        cleaned = [clean_text(t) for t in texts]
        if self.embedder is not None and getattr(self.embedder, "corpus_embeddings", None) is not None:
            vecs = self.embedder.encode(cleaned)
        else:
            vecs = self.vectorizer.transform(cleaned).toarray()

        labels = list(self.class_prototypes.keys())
        proto_mat = np.vstack([self.class_prototypes[l] for l in labels])
        sims = cosine_similarity(vecs, proto_mat)

        outputs: List[Dict[str, Any]] = []
        for row in sims:
            exp = np.exp(row * 5.0 - np.max(row * 5.0))
            probs = exp / np.sum(exp)
            best_idx = int(np.argmax(probs))
            outputs.append(
                {
                    "label": labels[best_idx],
                    "confidence": round(float(probs[best_idx]), 4),
                    "similarities": {l: round(float(s), 4) for l, s in zip(labels, row)},
                }
            )
        return outputs
