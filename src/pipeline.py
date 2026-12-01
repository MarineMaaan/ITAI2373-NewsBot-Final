"""Unified NewsBot Intelligence System 2.0 platform orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import pandas as pd

from config.settings import Settings, get_settings
from src.analysis.classifier import NewsClassifier
from src.analysis.topic_modeler import TopicModeler
from src.conversation.query_processor import QueryProcessor
from src.data_processing.data_validator import DataValidator, make_splits
from src.data_processing.text_preprocessor import enrich_dataframe
from src.language_models.embeddings import SemanticEmbedder
from src.language_models.generator import ContentGenerator
from src.multilingual.cross_lingual_analyzer import CrossLingualAnalyzer
from src.research.bias_fact_checker import BiasDetector, FactChecker, UserPersonalizer
from src.utils.export import ReportExporter


class NewsBotPlatform:
    """End-to-end orchestrator integrating Modules A-D and Advanced Research Extensions."""

    def __init__(self, settings: Optional[Settings] = None, load_nlp: bool = True) -> None:
        self.settings = settings or get_settings()
        self.validator = DataValidator(
            categories=self.settings.categories,
            min_words=self.settings.min_article_words,
            min_rows=self.settings.min_corpus_articles,
            max_rows=self.settings.max_corpus_articles,
            seed=self.settings.seed,
        )
        self.classifier = NewsClassifier(
            seed=self.settings.seed,
            spacy_model=self.settings.spacy_model,
            load_nlp=load_nlp,
        )
        self.topic_modeler = TopicModeler(
            n_topics=self.settings.default_n_topics,
            method=self.settings.default_topic_method,
            seed=self.settings.seed,
        )
        self.embedder = SemanticEmbedder(
            model_name=self.settings.embedding_model,
            use_sentence_transformers=self.settings.enable_heavy_transformers,
            seed=self.settings.seed,
        )
        self.generator = ContentGenerator(summarizer=self.classifier.summarizer)
        self.multilingual = CrossLingualAnalyzer()
        self.bias_detector = BiasDetector()
        self.fact_checker = FactChecker(embedder=self.embedder)
        self.personalizer = UserPersonalizer()
        self.exporter = ReportExporter(self.settings.results_dir)
        self.query_processor = QueryProcessor(
            topic_modeler=self.topic_modeler,
            embedder=self.embedder,
        )

        self.corpus_df: Optional[pd.DataFrame] = None
        self.corpus_audit: Dict[str, Any] = {}
        self.training_summary: Dict[str, Any] = {}

    def fit_corpus(self, csv_source: Union[bytes, str, Path]) -> Dict[str, Any]:
        """Validate BBC CSV, enrich features, fit CV classifier, topics, and semantic index."""
        df, audit = self.validator.validate_csv(csv_source)
        enriched = enrich_dataframe(
            df,
            nlp=self.classifier.preprocessor.nlp,
            sia=self.classifier.preprocessor.sia,
            max_chars=self.settings.max_article_chars,
        )
        splits = make_splits(enriched, seed=self.settings.seed)
        clf_results = self.classifier.fit(enriched, splits)

        self.topic_modeler.fit_transform(enriched["processed"].tolist())
        self.embedder.fit_index(
            enriched["text"].tolist(),
            metadata=[
                {
                    "row_id": int(row["row_id"]),
                    "category": str(row["category"]),
                    "sentiment": float(row["sentiment"]),
                }
                for _, row in enriched.iterrows()
            ],
        )
        self.query_processor.set_corpus(enriched.to_dict("records"))
        self.corpus_df = enriched
        self.corpus_audit = audit
        self.training_summary = {
            "audit": audit,
            "selected_model": clf_results["selected_model"],
            "review_threshold": clf_results["review_threshold"],
            "n_topics": self.topic_modeler.n_topics,
        }
        return self.training_summary

    def analyze_article(self, text: str, include_research: bool = True) -> Dict[str, Any]:
        """Run full multilingual, classification, sentiment, NER, topic, and summary analysis."""
        lang_info = self.multilingual.detector.detect(text)
        working_text = text
        translation = None
        if lang_info["language"] != "en":
            translation = self.multilingual.translator.translate(
                text, target_lang="en", source_lang=str(lang_info["language"])
            )
            working_text = translation["translated_text"]

        classification = self.classifier.predict(working_text)
        sentiment = self.classifier.get_sentiment(working_text)
        entities = self.classifier.extract_entities(working_text)
        topics = self.topic_modeler.get_article_topics(working_text)
        summary = self.classifier.summarize(working_text)

        payload: Dict[str, Any] = {
            "text": working_text,
            "language": lang_info,
            "translation": translation,
            "classification": classification,
            "sentiment": sentiment,
            "entities": entities,
            "topics": topics,
            "summary": summary,
        }
        payload["enhancement"] = self.generator.enhance_article(payload)

        if include_research:
            payload["bias_analysis"] = self.bias_detector.analyze_bias(working_text)
            payload["fact_check"] = self.fact_checker.verify_article(working_text)

        return payload

    def analyze_batch(self, texts: Sequence[str]) -> List[Dict[str, Any]]:
        """Analyze multiple articles and compute aggregate corpus insights."""
        return [self.analyze_article(t, include_research=True) for t in texts]

    def query(self, user_query: str, return_structured: bool = False) -> Any:
        """Process natural language conversational query against indexed corpus."""
        return self.query_processor.process(user_query, return_structured=return_structured)
