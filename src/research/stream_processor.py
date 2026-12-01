"""Research extension: Real-time live news stream processing and emerging trend prediction."""

from __future__ import annotations

import logging
from collections import Counter, deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence

import numpy as np

from src.data_processing.text_preprocessor import clean_text

logger = logging.getLogger(__name__)


class LiveStreamProcessor:
    """Sliding-window stream processor for RSS/Atom feeds and live JSON news streams."""

    def __init__(self, classifier: Optional[Any] = None, window_size: int = 200) -> None:
        self.classifier = classifier
        self.window_size = window_size
        self.buffer: Deque[Dict[str, Any]] = deque(maxlen=window_size)
        self.seen_hashes: set[int] = set()

    def ingest_rss(self, feed_url: str, max_items: int = 25) -> List[Dict[str, Any]]:
        """Fetch live RSS/Atom entries via feedparser and route through stream processor."""
        try:
            import feedparser
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("feedparser is required for live RSS ingestion.") from exc

        parsed = feedparser.parse(feed_url)
        items = []
        for entry in parsed.get("entries", [])[:max_items]:
            title = getattr(entry, "title", "")
            summary = getattr(entry, "summary", "")
            published = getattr(entry, "published", datetime.now(timezone.utc).isoformat())
            items.append({"text": f"{title}. {summary}".strip(), "timestamp": published, "source": feed_url})
        return self.process_stream(items)

    def process_stream(self, items: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Deduplicate, classify, score sentiment, and append incoming stream events."""
        processed: List[Dict[str, Any]] = []
        for item in items:
            cleaned = clean_text(item.get("text", ""))
            if len(cleaned.split()) < 4:
                continue
            key = hash(cleaned.casefold())
            if key in self.seen_hashes:
                continue
            self.seen_hashes.add(key)

            event: Dict[str, Any] = {
                "text": cleaned,
                "timestamp": item.get("timestamp", datetime.now(timezone.utc).isoformat()),
                "source": item.get("source", "stream"),
            }
            if self.classifier is not None:
                event["classification"] = self.classifier.predict(cleaned)
                event["sentiment"] = self.classifier.get_sentiment(cleaned)
            self.buffer.append(event)
            processed.append(event)
        return processed

    def stream_summary(self) -> Dict[str, Any]:
        """Return live window category and sentiment breakdown."""
        if not self.buffer:
            return {"window_count": 0, "categories": {}, "mean_sentiment": 0.0}
        cats = Counter(
            e.get("classification", {}).get("category", "unclassified") for e in self.buffer
        )
        sents = [
            float(e.get("sentiment", {}).get("compound", 0.0))
            for e in self.buffer
            if "sentiment" in e
        ]
        return {
            "window_count": len(self.buffer),
            "categories": dict(cats),
            "mean_sentiment": round(float(np.mean(sents)) if sents else 0.0, 4),
        }


class TrendPredictor:
    """Forecasts emerging topics and keyword bursts across sequential news batches."""

    def forecast_keywords(
        self,
        windowed_texts: Sequence[Sequence[str]],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """Compute keyword velocity (linear slope) and latest-window burst ratio."""
        if len(windowed_texts) < 2:
            raise ValueError("At least two time windows are required to forecast trends.")

        window_counts: List[Counter] = []
        vocab: set[str] = set()
        for texts in windowed_texts:
            counts: Counter = Counter()
            for doc in texts:
                words = [w.lower() for w in clean_text(doc).split() if len(w) > 4 and w.isalpha()]
                counts.update(set(words))
            total = max(1, len(texts))
            norm_counts = Counter({w: c / total for w, c in counts.items()})
            window_counts.append(norm_counts)
            vocab.update(norm_counts.keys())

        x = np.arange(len(windowed_texts), dtype=float)
        forecasts: List[Dict[str, Any]] = []
        for word in vocab:
            series = np.array([wc.get(word, 0.0) for wc in window_counts], dtype=float)
            if np.max(series) == 0:
                continue
            slope = float(np.polyfit(x, series, 1)[0])
            predicted_next = float(max(0.0, series[-1] + slope))
            baseline = float(np.mean(series[:-1])) if len(series) > 1 else 0.0
            burst_ratio = float((series[-1] + 0.01) / (baseline + 0.01))
            forecasts.append(
                {
                    "term": word,
                    "latest_rate": round(float(series[-1]), 4),
                    "velocity_slope": round(slope, 4),
                    "forecast_next_rate": round(predicted_next, 4),
                    "burst_ratio": round(burst_ratio, 3),
                    "trend_status": "surging" if slope > 0.05 and burst_ratio > 1.3 else "rising" if slope > 0 else "cooling",
                }
            )
        forecasts.sort(key=lambda r: (r["velocity_slope"], r["burst_ratio"]), reverse=True)
        return forecasts[:top_k]
