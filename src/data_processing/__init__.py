"""Data processing, validation, and feature engineering modules."""

from src.data_processing.data_validator import DataValidator, make_splits, read_bbc_csv
from src.data_processing.feature_extractor import (
    FeatureExtractor,
    SyntaxFeatures,
    TextField,
    hybrid_pipeline,
    text_pipeline,
)
from src.data_processing.text_preprocessor import (
    TextPreprocessor,
    clean_text,
    doc_features,
    enrich_dataframe,
)

__all__ = [
    "DataValidator",
    "FeatureExtractor",
    "SyntaxFeatures",
    "TextField",
    "TextPreprocessor",
    "clean_text",
    "doc_features",
    "enrich_dataframe",
    "hybrid_pipeline",
    "make_splits",
    "read_bbc_csv",
    "text_pipeline",
]
