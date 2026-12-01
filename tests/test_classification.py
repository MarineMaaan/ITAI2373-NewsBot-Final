"""Unit tests for multi-level news classification, sentiment, NER, and few-shot models."""

import numpy as np
import pandas as pd

from src.analysis.classifier import NewsClassifier
from src.analysis.ner_extractor import NERExtractor
from src.analysis.sentiment_analyzer import SentimentAnalyzer
from src.data_processing.data_validator import make_splits
from src.research.transformer_classifier import FewShotClassifier, TransformerNewsClassifier


def _synthetic_news_df() -> pd.DataFrame:
    templates = {
        "business": "central bank market shares profit revenue investor economy company growth",
        "entertainment": "film cinema actor actress music album concert festival award director",
        "politics": "parliament government election minister policy law voter campaign debate",
        "sport": "football league match goal striker coach stadium tournament champion",
        "tech": "software processor computer internet security data network mobile algorithm",
    }
    rows = []
    for cat, words in templates.items():
        for i in range(16):
            rows.append(
                {
                    "text": f"Article {i} discusses {words} in detail.",
                    "processed": f"{words} article detail",
                    "category": cat,
                    "sentiment": 0.2,
                }
            )
    return pd.DataFrame(rows)


def test_classifier_bootstrap_and_fitted_cv():
    clf = NewsClassifier(load_nlp=False)
    boot = clf.predict("A football striker scored two goals in the championship league match.")
    assert boot["category"] == "sport"
    assert "subcategory" in boot

    df = _synthetic_news_df()
    splits = make_splits(df, seed=42)
    results = clf.fit(df, splits, n_splits=3)
    assert results["selected_model"] in {
        "Naive Bayes",
        "Logistic Regression",
        "Linear SVM",
        "Random Forest",
    }
    pred = clf.predict("Software engineers released a new security update for cloud processor networks.")
    assert pred["category"] == "tech"
    assert 0.0 <= pred["confidence"] <= 1.0


def test_sentiment_and_ner_fallback():
    sa = SentimentAnalyzer(sia=None)
    res = sa.analyze("The studio celebrated a huge victory and record success!")
    assert res["label"] in {"positive", "neutral", "negative"}
    assert "sentence_arc" in res

    ner = NERExtractor(nlp=None)
    ent_out = ner.extract("Acme Corp raised $50 million in New York.")
    assert any(e["label"] == "MONEY" for e in ent_out["entities"])


def test_few_shot_and_transformer_surrogate():
    fs = FewShotClassifier()
    counts = fs.fit_support_set(
        {
            "climate": ["solar wind renewable energy emissions carbon"],
            "gaming": ["game console frame rate studio developer"],
        }
    )
    assert counts["climate"] == 1
    preds = fs.predict(["New solar turbine lowers carbon emissions."])
    assert preds[0]["label"] == "climate"

    tr = TransformerNewsClassifier(use_transformers=False)
    tr.fit(
        ["bank profit market", "stock shares economy", "football goal match", "league striker stadium"],
        ["business", "business", "sport", "sport"],
    )
    assert tr.predict(["football match goal"])[0]["label"] == "sport"
