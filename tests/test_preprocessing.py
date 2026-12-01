"""Unit tests for data validation, text preprocessing, and feature extraction."""

import numpy as np
import pandas as pd
import pytest

from src.data_processing.data_validator import DataValidator, make_splits, read_bbc_csv
from src.data_processing.feature_extractor import FeatureExtractor, text_pipeline
from src.data_processing.text_preprocessor import TextPreprocessor, clean_text
from sklearn.linear_model import LogisticRegression


def test_clean_text_handles_html_urls_and_nulls():
    assert clean_text(None) == ""
    assert clean_text(np.nan) == ""
    cleaned = clean_text("<p>Studio &amp; Bank earned $25m</p> https://example.com/news")
    assert cleaned == "Studio & Bank earned $25m"


def test_read_bbc_csv_rejects_unlabeled_and_conflicting_duplicates():
    with pytest.raises(ValueError, match="Train.csv"):
        read_bbc_csv(b"ArticleId,Text\n1,Sample article body\n")

    with pytest.raises(ValueError, match="conflicting"):
        read_bbc_csv(
            b"Text,Category\nIdentical article text here.,business\nIDENTICAL ARTICLE TEXT HERE!,sport\n"
        )


def test_make_splits_disjoint_stratified():
    df = pd.DataFrame({"category": np.repeat(["business", "entertainment", "politics", "sport", "tech"], 100)})
    tr, va, te = make_splits(df, seed=42)
    assert len(tr) == 350 and len(va) == 75 and len(te) == 75
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))


def test_text_preprocessor_and_pipeline_leakage_guard():
    prep = TextPreprocessor(load_models=False)
    rec = prep.extract_features("Markets rallied strongly as banks reported higher annual profits.")
    assert "markets" in rec["processed"]

    pipe = text_pipeline(LogisticRegression())
    X_train = [
        {"processed": "bank profit company market"},
        {"processed": "bank shares investor growth"},
        {"processed": "football goal match team"},
        {"processed": "football player league stadium"},
    ]
    pipe.fit(X_train, ["business", "business", "sport", "sport"])
    vocab_before = set(pipe.named_steps["tfidf"].vocabulary_)
    pipe.predict([{"processed": "unseenholdouttoken football goal"}])
    assert vocab_before == set(pipe.named_steps["tfidf"].vocabulary_)
    assert "unseenholdouttoken" not in vocab_before


def test_feature_extractor_custom_features_shape():
    extractor = FeatureExtractor()
    records = [
        {"syntax": {"sentence_length": 12.0, "dependency_distance": 2.1, "passive_rate": 0.1, "clause_rate": 0.05},
         "pos": {"NOUN": 0.3, "VERB": 0.2, "ADJ": 0.1, "PROPN": 0.05, "NUM": 0.02},
         "sentiment": 0.4, "entities": [{"text": "Acme"}], "relations": [], "text": "Sample text"},
    ]
    mat = extractor.extract_custom_features(records)
    assert mat.shape == (1, 13)


def test_validator_single_article_bounds():
    validator = DataValidator()
    with pytest.raises(ValueError, match="words"):
        validator.validate_single_article("Too short")
