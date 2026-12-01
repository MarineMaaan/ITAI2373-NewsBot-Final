"""Data validation, deduplication, audit reporting, and stratified split utilities."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_processing.text_preprocessor import clean_text

DEFAULT_CATEGORIES = ("business", "entertainment", "politics", "sport", "tech")


def read_bbc_csv(
    source: Union[bytes, str, Path],
    categories: Iterable[str] = DEFAULT_CATEGORIES,
    min_words: int = 40,
    min_rows: int = 500,
    max_rows: int = 2_000,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate and deduplicate labeled BBC CSV bytes or path before any data split.

    Canonical duplicate texts are removed prior to train/val/test splitting.
    Conflicting labels on canonical duplicates fail loudly.
    """
    if isinstance(source, (str, Path)):
        payload = Path(source).read_bytes()
    else:
        payload = bytes(source)

    df = pd.read_csv(io.BytesIO(payload))
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.rename(columns={"content": "text", "articleid": "article_id"})
    if not {"text", "category"}.issubset(df.columns):
        raise ValueError(
            "Upload BBC News Train.csv with Text and Category columns; unlabeled Test.csv is invalid."
        )

    audit: Dict[str, Any] = {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "uploaded_rows": int(len(df)),
    }
    df = df.dropna(subset=["text", "category"]).copy()
    audit["missing_removed"] = audit["uploaded_rows"] - int(len(df))

    df["text"] = df["text"].map(clean_text)
    df["category"] = (
        df["category"]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace({"sports": "sport", "technology": "tech"})
    )

    valid_categories = set(categories)
    unknown = set(df["category"]) - valid_categories
    if unknown:
        raise ValueError(f"Unexpected category labels: {sorted(unknown)}")

    df["canonical"] = (
        df["text"].str.casefold().str.replace(r"[^\w]+", " ", regex=True).str.strip()
    )
    if (df.groupby("canonical")["category"].nunique() > 1).any():
        raise ValueError("Duplicate text has conflicting labels; resolve the source before training.")

    before_dedup = len(df)
    df = df.drop_duplicates("canonical")
    audit["duplicates_removed"] = int(before_dedup - len(df))

    substantial = df["text"].str.split().str.len().ge(min_words)
    english_screen = df["text"].str.lower().str.contains(
        r"\b(?:the|and|of|to|in|was|is|for)\b", regex=True
    )
    audit["short_or_language_screen_removed"] = int((~(substantial & english_screen)).sum())
    df = df[substantial & english_screen].copy()

    if df["category"].nunique() < 4 or len(df) < min_rows:
        raise ValueError(
            f"Need at least {min_rows} substantial English articles across at least four categories."
        )
    if len(df) > max_rows:
        df, _ = train_test_split(
            df, train_size=max_rows, stratify=df["category"], random_state=seed
        )
    if df["category"].value_counts().min() < 10:
        raise ValueError("Each category needs at least ten valid articles for stratified evaluation.")

    df = df.reset_index(drop=True)
    df["row_id"] = np.arange(len(df))
    audit["retained_rows"] = int(len(df))
    audit["category_counts"] = {
        str(k): int(v) for k, v in df["category"].value_counts().sort_index().items()
    }
    alpha_count = sum(c.isalpha() for t in df["text"] for c in t)
    upper_count = sum(c.isupper() for t in df["text"] for c in t)
    audit["uppercase_letter_fraction"] = float(upper_count / max(1, alpha_count))
    return df, audit


def make_splits(
    df: pd.DataFrame, seed: int = 42, test_and_val_fraction: float = 0.30
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create disjoint stratified 70/15/15 train, validation, and test index arrays."""
    indices = np.arange(len(df))
    train, rest = train_test_split(
        indices,
        test_size=test_and_val_fraction,
        stratify=df["category"],
        random_state=seed,
    )
    val, test = train_test_split(
        rest,
        test_size=0.5,
        stratify=df.iloc[rest]["category"],
        random_state=seed,
    )
    assert not (set(train) & set(test) or set(train) & set(val) or set(val) & set(test))
    return train, val, test


class DataValidator:
    """Object-oriented data quality validator for newsroom CSV and article payloads."""

    def __init__(
        self,
        categories: Iterable[str] = DEFAULT_CATEGORIES,
        min_words: int = 40,
        min_rows: int = 500,
        max_rows: int = 2_000,
        seed: int = 42,
    ) -> None:
        self.categories = tuple(categories)
        self.min_words = min_words
        self.min_rows = min_rows
        self.max_rows = max_rows
        self.seed = seed

    def validate_csv(self, source: Union[bytes, str, Path]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Validate a BBC-format CSV file and return cleaned DataFrame and audit dict."""
        return read_bbc_csv(
            source,
            categories=self.categories,
            min_words=self.min_words,
            min_rows=self.min_rows,
            max_rows=self.max_rows,
            seed=self.seed,
        )

    def validate_single_article(self, text: Any, min_words: int = 8, max_chars: int = 100_000) -> str:
        """Validate and clean a single incoming article for real-time inference."""
        cleaned = clean_text(text)
        if len(cleaned.split()) < min_words:
            raise ValueError(f"Please provide at least {min_words} words of article text.")
        if len(cleaned) > max_chars:
            raise ValueError(f"Please keep articles below {max_chars:,} characters.")
        return cleaned

    def quality_report(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Summarize missingness, word counts, and class balance for a DataFrame."""
        word_counts = df["text"].astype(str).str.split().str.len()
        return {
            "row_count": int(len(df)),
            "null_text": int(df["text"].isna().sum()),
            "null_category": int(df["category"].isna().sum()) if "category" in df.columns else 0,
            "min_words": int(word_counts.min()) if len(word_counts) else 0,
            "median_words": float(word_counts.median()) if len(word_counts) else 0.0,
            "max_words": int(word_counts.max()) if len(word_counts) else 0,
            "category_balance": (
                df["category"].value_counts().to_dict() if "category" in df.columns else {}
            ),
        }
