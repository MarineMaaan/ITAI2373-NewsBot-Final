"""Research extension: Multimodal integration of article text with images and video metadata."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data_processing.text_preprocessor import clean_text

logger = logging.getLogger(__name__)


class MultimodalNewsAnalyzer:
    """Analyzes news stories combining article body text, image captions, and video transcripts/metadata."""

    def __init__(self, use_clip: bool = False) -> None:
        self.use_clip = use_clip
        self._clip_model: Optional[Any] = None
        self._clip_processor: Optional[Any] = None

    def _ensure_clip(self) -> bool:
        if not self.use_clip:
            return False
        if self._clip_model is not None:
            return True
        try:
            from transformers import CLIPModel, CLIPProcessor

            self._clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            self._clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            return True
        except Exception as exc:  # pragma: no cover
            logger.warning("CLIP model unavailable (%s); using textual/metadata cross-modal fusion.", exc)
            self.use_clip = False
            return False

    def inspect_image_metadata(self, image_path: Optional[Path] = None) -> Dict[str, Any]:
        """Inspect visual media dimensions and aspect properties via Pillow when local path exists."""
        if image_path is None or not Path(image_path).exists():
            return {"present": False}
        try:
            from PIL import Image

            with Image.open(image_path) as img:
                return {
                    "present": True,
                    "format": img.format,
                    "width": int(img.width),
                    "height": int(img.height),
                    "mode": img.mode,
                }
        except Exception as exc:
            return {"present": False, "error": str(exc)}

    def analyze(
        self,
        article_text: str,
        image_captions: Sequence[str] = (),
        video_transcript: str = "",
        video_metadata: Optional[Dict[str, Any]] = None,
        image_paths: Sequence[Path] = (),
    ) -> Dict[str, Any]:
        """Fuse text, image captions, and video cues and compute cross-modal alignment."""
        body = clean_text(article_text)
        if not body:
            raise ValueError("Article text is required for multimodal analysis.")

        captions = [clean_text(c) for c in image_captions if clean_text(c)]
        transcript = clean_text(video_transcript)

        # Measure semantic alignment between article body and attached captions/transcript
        alignment_scores: List[float] = []
        aux_texts = captions + ([transcript] if transcript else [])
        if aux_texts:
            vec = TfidfVectorizer(stop_words="english")
            try:
                mat = vec.fit_transform([body, *aux_texts])
                sims = cosine_similarity(mat[0:1], mat[1:]).ravel()
                alignment_scores = [round(float(s), 4) for s in sims]
            except ValueError:
                alignment_scores = [0.0 for _ in aux_texts]

        visual_meta = [self.inspect_image_metadata(p) for p in image_paths]
        fused_text = " ".join([body, *captions, transcript]).strip()

        return {
            "modalities_present": {
                "text": True,
                "images": len(captions) > 0 or any(m.get("present") for m in visual_meta),
                "video": bool(transcript or video_metadata),
            },
            "mean_cross_modal_alignment": (
                round(sum(alignment_scores) / len(alignment_scores), 4) if alignment_scores else None
            ),
            "alignment_scores": alignment_scores,
            "visual_metadata": visual_meta,
            "video_metadata": video_metadata or {},
            "fused_word_count": len(fused_text.split()),
            "fused_text": fused_text,
        }
