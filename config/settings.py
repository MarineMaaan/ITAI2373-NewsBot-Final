"""Central configuration management for NewsBot Intelligence System 2.0.

Provides deterministic defaults carried forward from the midterm foundation
alongside configuration options for topic modeling, language models,
multilingual translation, conversational state, research extensions, and web UI.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Settings:
    """Typed configuration container for all NewsBot 2.0 modules."""

    # Core reproducibility and corpus bounds
    seed: int = 42
    categories: List[str] = field(
        default_factory=lambda: ["business", "entertainment", "politics", "sport", "tech"]
    )
    entity_labels: List[str] = field(
        default_factory=lambda: ["PERSON", "ORG", "GPE", "DATE", "MONEY"]
    )
    min_article_words: int = 40
    min_inference_words: int = 8
    max_article_chars: int = 100_000
    max_corpus_articles: int = 2_000
    min_corpus_articles: int = 500
    review_coverage_quantile: float = 0.20

    # Directory layout
    project_root: Path = PROJECT_ROOT
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    raw_data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "raw")
    processed_data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "processed")
    models_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "models")
    results_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "results")
    reports_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "reports")

    # NLP model identifiers (configurable via environment variables)
    spacy_model: str = os.getenv("NEWSBOT_SPACY_MODEL", "en_core_web_sm")
    summarization_model: str = os.getenv("NEWSBOT_SUMMARY_MODEL", "facebook/bart-large-cnn")
    embedding_model: str = os.getenv(
        "NEWSBOT_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    transformer_classifier_model: str = os.getenv(
        "NEWSBOT_TRANSFORMER_MODEL", "distilbert-base-uncased"
    )
    zero_shot_model: str = os.getenv("NEWSBOT_ZEROSHOT_MODEL", "facebook/bart-large-mnli")

    # Topic modeling settings
    default_n_topics: int = int(os.getenv("NEWSBOT_N_TOPICS", "10"))
    default_topic_method: str = os.getenv("NEWSBOT_TOPIC_METHOD", "lda")
    topic_max_features: int = 5_000
    topic_min_df: int = 2
    topic_max_df: float = 0.92

    # Offline / lightweight safety switch for CPU or air-gapped testing
    enable_heavy_transformers: bool = (
        os.getenv("NEWSBOT_ENABLE_TRANSFORMERS", "false").lower() == "true"
    )
    enable_external_translation: bool = (
        os.getenv("NEWSBOT_ENABLE_TRANSLATION_API", "false").lower() == "true"
    )

    # Web application settings
    flask_host: str = os.getenv("NEWSBOT_HOST", "0.0.0.0")
    flask_port: int = int(os.getenv("NEWSBOT_PORT", "5000"))
    flask_debug: bool = os.getenv("NEWSBOT_DEBUG", "false").lower() == "true"
    flask_secret_key: str = os.getenv("FLASK_SECRET_KEY", "newsbot-2-dev-secret-change-in-prod")
    max_batch_articles: int = 250

    def ensure_directories(self) -> None:
        """Create configured data and artifact directories if they do not exist."""
        for directory in (
            self.raw_data_dir,
            self.processed_data_dir,
            self.models_dir,
            self.results_dir,
            self.reports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def load_api_keys(keys_path: Optional[Path] = None) -> Dict[str, str]:
    """Load optional key=value secrets from config/api_keys.txt or environment.

    Never raises if the optional local file is absent; environment variables
    always take precedence over file values.
    """
    keys: Dict[str, str] = {}
    candidate = keys_path or (PROJECT_ROOT / "config" / "api_keys.txt")
    if candidate.exists():
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if value and not value.startswith("your-"):
                keys[key] = value

    for env_key in (
        "OPENAI_API_KEY",
        "HUGGINGFACE_TOKEN",
        "DEEPL_API_KEY",
        "NEWSAPI_KEY",
        "FLASK_SECRET_KEY",
    ):
        env_val = os.getenv(env_key)
        if env_val:
            keys[env_key] = env_val
    return keys


def get_settings() -> Settings:
    """Return an initialized Settings object with directories ensured."""
    settings = Settings()
    settings.ensure_directories()
    return settings
