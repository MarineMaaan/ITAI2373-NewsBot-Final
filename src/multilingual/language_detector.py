"""Automatic language identification using langdetect with script/function-word fallback."""

from __future__ import annotations

import logging
import re
from typing import Dict

from src.data_processing.text_preprocessor import clean_text

logger = logging.getLogger(__name__)

LANGUAGE_NAMES: Dict[str, str] = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "it": "Italian",
    "zh": "Chinese",
    "ja": "Japanese",
    "ar": "Arabic",
    "ru": "Russian",
}

FUNCTION_WORDS: Dict[str, set[str]] = {
    "en": {"the", "and", "of", "to", "in", "that", "is", "was", "for", "with"},
    "es": {"el", "la", "los", "las", "de", "en", "que", "por", "para", "con", "una"},
    "fr": {"le", "la", "les", "de", "des", "et", "dans", "pour", "avec", "est", "une"},
    "de": {"der", "die", "das", "und", "in", "von", "mit", "zu", "ist", "ein", "eine"},
    "pt": {"o", "a", "os", "as", "de", "em", "que", "para", "com", "uma", "nao"},
    "it": {"il", "lo", "la", "di", "che", "in", "per", "con", "una", "del", "sono"},
}


class LanguageDetector:
    """Identifies article language and confidence score."""

    def __init__(self, use_langdetect: bool = True) -> None:
        self.use_langdetect = use_langdetect

    def _heuristic_detect(self, text: str) -> Dict[str, object]:
        if re.search(r"[\u4e00-\u9fff]", text):
            return {"language": "zh", "language_name": "Chinese", "confidence": 0.95, "method": "script"}
        if re.search(r"[\u3040-\u30ff]", text):
            return {"language": "ja", "language_name": "Japanese", "confidence": 0.95, "method": "script"}
        if re.search(r"[\u0600-\u06ff]", text):
            return {"language": "ar", "language_name": "Arabic", "confidence": 0.95, "method": "script"}
        if re.search(r"[\u0400-\u04ff]", text):
            return {"language": "ru", "language_name": "Russian", "confidence": 0.95, "method": "script"}

        words = re.findall(r"[a-zA-ZÀ-ÿ]+", text.lower())
        scores = {
            lang: sum(w in vocab for w in words)
            for lang, vocab in FUNCTION_WORDS.items()
        }
        best_lang = max(scores, key=scores.get) if words else "en"
        total_hits = sum(scores.values())
        confidence = (scores[best_lang] / total_hits) if total_hits > 0 else 0.50
        if total_hits == 0:
            best_lang = "en"
        return {
            "language": best_lang,
            "language_name": LANGUAGE_NAMES.get(best_lang, best_lang.upper()),
            "confidence": round(float(confidence), 4),
            "method": "function-word-heuristic",
        }

    def detect(self, text: str) -> Dict[str, object]:
        """Detect primary language of an article."""
        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError("Cannot detect language of empty text.")

        if self.use_langdetect:
            try:
                from langdetect import detect_langs

                candidates = detect_langs(cleaned)
                if candidates:
                    top = candidates[0]
                    code = str(top.lang)[:2]
                    return {
                        "language": code,
                        "language_name": LANGUAGE_NAMES.get(code, code.upper()),
                        "confidence": round(float(top.prob), 4),
                        "method": "langdetect",
                    }
            except Exception as exc:  # pragma: no cover
                logger.debug("langdetect fallback (%s)", exc)

        return self._heuristic_detect(cleaned)
