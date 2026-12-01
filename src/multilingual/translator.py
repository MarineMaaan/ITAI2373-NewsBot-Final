"""Translation services supporting external translators and deterministic glossary fallback."""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Dict, Optional

from src.data_processing.text_preprocessor import clean_text

logger = logging.getLogger(__name__)

# Expanded multi-language domain glossary (Spanish, French, German -> English)
MULTILINGUAL_GLOSSARY: Dict[str, Dict[str, str]] = {
    "es": {
        "empresa": "company", "acciones": "shares", "mercado": "market", "beneficios": "profits",
        "banco": "bank", "inversores": "investors", "economia": "economy", "ventas": "sales",
        "crecimiento": "growth", "precio": "price", "equipo": "team", "partido": "match",
        "gol": "goal", "futbol": "football", "liga": "league", "jugador": "player",
        "entrenador": "coach", "estadio": "stadium", "victoria": "victory", "torneo": "tournament",
        "gobierno": "government", "elecciones": "election", "ministro": "minister",
        "parlamento": "parliament", "votantes": "voters", "ley": "law", "politica": "policy",
        "presidente": "president", "votos": "votes", "pelicula": "film", "actor": "actor",
        "musica": "music", "cine": "cinema", "premio": "award", "cantante": "singer",
        "album": "album", "concierto": "concert", "actriz": "actress", "festival": "festival",
        "software": "software", "ordenador": "computer", "internet": "internet",
        "tecnologia": "technology", "usuarios": "users", "seguridad": "security",
        "procesador": "processor", "datos": "data", "red": "network", "movil": "mobile",
        "informe": "report", "analiza": "examines", "resultados": "results", "nuevo": "new",
        "nueva": "new", "investigacion": "investigation", "expertos": "experts",
    },
    "fr": {
        "entreprise": "company", "actions": "shares", "marche": "market", "profits": "profits",
        "banque": "bank", "economie": "economy", "equipe": "team", "match": "match",
        "football": "football", "ligue": "league", "joueur": "player", "victoire": "victory",
        "gouvernement": "government", "elections": "election", "ministre": "minister",
        "parlement": "parliament", "loi": "law", "politique": "policy", "film": "film",
        "musique": "music", "cinema": "cinema", "prix": "award", "logiciel": "software",
        "ordinateur": "computer", "technologie": "technology", "donnees": "data",
        "securite": "security", "reseau": "network", "rapport": "report",
    },
    "de": {
        "unternehmen": "company", "aktien": "shares", "markt": "market", "gewinn": "profits",
        "bank": "bank", "wirtschaft": "economy", "mannschaft": "team", "spiel": "match",
        "fussball": "football", "liga": "league", "spieler": "player", "sieg": "victory",
        "regierung": "government", "wahlen": "election", "minister": "minister",
        "parlament": "parliament", "gesetz": "law", "politik": "policy", "film": "film",
        "musik": "music", "kino": "cinema", "preis": "award", "software": "software",
        "computer": "computer", "technologie": "technology", "daten": "data",
        "sicherheit": "security", "netzwerk": "network", "bericht": "report",
    },
}


class NewsTranslator:
    """Provides cross-language translation via deep-translator or domain glossary fallback."""

    def __init__(self, use_external_api: bool = False) -> None:
        self.use_external_api = use_external_api
        self._cache: Dict[tuple[str, str, str], str] = {}

    @staticmethod
    def _strip_accents(text: str) -> str:
        return "".join(
            ch for ch in unicodedata.normalize("NFD", text) if not unicodedata.combining(ch)
        )

    def _glossary_translate(self, text: str, source_lang: str) -> str:
        glossary = MULTILINGUAL_GLOSSARY.get(source_lang, {})
        if not glossary:
            # Merge all known glossaries if language code is unmapped
            glossary = {k: v for sub in MULTILINGUAL_GLOSSARY.values() for k, v in sub.items()}
        normalized = self._strip_accents(text.lower())
        return re.sub(r"\b\w+\b", lambda m: glossary.get(m.group(), m.group()), normalized)

    def translate(
        self,
        text: str,
        target_lang: str = "en",
        source_lang: Optional[str] = None,
    ) -> Dict[str, str]:
        """Translate article text to target language and return translation metadata."""
        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError("Cannot translate empty text.")
        src = (source_lang or "auto").lower()[:2] if source_lang else "auto"
        tgt = target_lang.lower()[:2]

        if src == tgt:
            return {"translated_text": cleaned, "source_lang": src, "target_lang": tgt, "method": "identity"}

        cache_key = (src, tgt, cleaned)
        if cache_key in self._cache:
            return {
                "translated_text": self._cache[cache_key],
                "source_lang": src,
                "target_lang": tgt,
                "method": "cache",
            }

        if self.use_external_api:
            try:
                from deep_translator import GoogleTranslator

                translated = GoogleTranslator(source=src, target=tgt).translate(cleaned[:4500])
                self._cache[cache_key] = translated
                return {
                    "translated_text": translated,
                    "source_lang": src,
                    "target_lang": tgt,
                    "method": "deep-translator",
                }
            except Exception as exc:  # pragma: no cover
                logger.warning("External translator failed (%s); falling back to domain glossary.", exc)

        translated = self._glossary_translate(cleaned, src)
        self._cache[cache_key] = translated
        return {
            "translated_text": translated,
            "source_lang": src,
            "target_lang": tgt,
            "method": "domain-glossary-fallback",
        }
