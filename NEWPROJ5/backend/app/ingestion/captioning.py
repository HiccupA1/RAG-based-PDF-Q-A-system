from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image

from .config import IngestionConfig

LOGGER = logging.getLogger(__name__)


@dataclass
class ImageCaptioner:
    """
    Lazy-initialized local image captioner.

    The captioner uses Hugging Face transformers when installed and
    available. If not available, the pipeline continues with None captions.
    """

    model_name: str = "Salesforce/blip-image-captioning-base"
    device: str = "cpu"

    _pipeline: Optional[callable] = None
    _disabled: bool = False

    def __post_init__(self) -> None:
        if self.device == "auto":
            self.device = "cpu"

    def caption(self, image_path: Path) -> Optional[str]:
        if self._disabled:
            return None

        pipeline_fn = self._pipeline
        if pipeline_fn is None:
            try:
                import torch  # type: ignore
                from transformers import pipeline  # type: ignore

                device = 0 if (self.device == "cuda" and torch.cuda.is_available()) else -1
                pipeline_fn = pipeline(
                    task="image-to-text",
                    model=self.model_name,
                    device=device,
                )
                self._pipeline = pipeline_fn
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning(
                    "Image captioning unavailable. Continuing without captions. Reason: %s",
                    exc,
                )
                self._disabled = True
                return None

        try:
            results = pipeline_fn(  # type: ignore[misc]
                Image.open(image_path).convert("RGB"),
                max_new_tokens=60,
            )
            if not results:
                return None
            caption = str(results[0].get("generated_text", "")).strip()
            return caption or None
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Captioning failed for %s: %s", image_path, exc)
            return None

    @classmethod
    def from_config(cls, config: IngestionConfig) -> "ImageCaptioner":
        return cls(model_name=config.caption_model, device=config.caption_device)
