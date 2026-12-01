"""Multilingual intelligence: language detection, translation, and cross-lingual analysis."""

from src.multilingual.cross_lingual_analyzer import CrossLingualAnalyzer
from src.multilingual.language_detector import LanguageDetector
from src.multilingual.translator import NewsTranslator

__all__ = ["CrossLingualAnalyzer", "LanguageDetector", "NewsTranslator"]
