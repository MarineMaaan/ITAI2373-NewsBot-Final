"""Bonus Advanced Research Extensions: transformers, few-shot, multimodal, streaming, bias, fact-check, trends, personalization."""

from src.research.bias_fact_checker import BiasDetector, FactChecker, UserPersonalizer
from src.research.multimodal_analyzer import MultimodalNewsAnalyzer
from src.research.stream_processor import LiveStreamProcessor, TrendPredictor
from src.research.transformer_classifier import FewShotClassifier, TransformerNewsClassifier

__all__ = [
    "BiasDetector",
    "FactChecker",
    "FewShotClassifier",
    "LiveStreamProcessor",
    "MultimodalNewsAnalyzer",
    "TransformerNewsClassifier",
    "TrendPredictor",
    "UserPersonalizer",
]
