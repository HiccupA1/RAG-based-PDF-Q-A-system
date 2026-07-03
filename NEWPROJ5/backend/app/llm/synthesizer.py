from __future__ import annotations

import logging
from dataclasses import dataclass

from app.core.config import Settings

LOGGER = logging.getLogger(__name__)


@dataclass
class SynthesisChunk:
    text: str
    sources: list[dict]


class LocalGenerator:
    """
    Optional local text generation with fallback extraction.
    If no model can be loaded, produce deterministic extractive summary tokens.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._pipeline = None
        self._ready = True

        if not settings.enable_llm_generation:
            self._ready = False
            return

        try:
            from transformers import pipeline  # type: ignore

            self._pipeline = pipeline(
                "text-generation",
                model=settings.llm_model,
                device=0 if settings.llm_device == "cuda" else -1,
            )
        except Exception as exc:
            LOGGER.warning("LLM generation disabled. Reason: %s", exc)
            self._ready = False
            self._pipeline = None

    def stream(self, query: str, contexts: list[dict], doc_ids: list[str] | None = None):
        source_snippets = []
        for source in contexts[: self.settings.final_top_k]:
            source_snippets.append(source.get("content", ""))

        if not source_snippets:
            yield "I could not find relevant content for that query."
            return

        prompt = (
            "You are an expert technical analyst. Respond with a concise answer grounded only on context.\n\n"
            f"User query: {query}\n\n"
            "Context:\n"
            + "\n---\n".join(source_snippets)
        )

        if self._ready and self._pipeline:
            try:
                answer = self._pipeline(
                    prompt,
                    max_new_tokens=self.settings.llm_max_tokens,
                    do_sample=False,
                    temperature=self.settings.llm_temperature,
                )[0]["generated_text"]
                # Strip potential prompt echo.
                generated = str(answer)[len(prompt):].strip()
                if not generated:
                    generated = self._fallback_sentence(source_snippets, query)
            except Exception as exc:
                LOGGER.warning("LLM stream failed: %s", exc)
                generated = self._fallback_sentence(source_snippets, query)
        else:
            generated = self._fallback_sentence(source_snippets, query)

        for token in self._tokenize_for_stream(generated):
            yield token

    def _fallback_sentence(self, snippets: list[str], query: str) -> str:
        base = " ".join(snippet.strip() for snippet in snippets if snippet.strip())
        if not base:
            return "I could not find a confident match for that query."
        return f"Based on the retrieved sections, here is a focused answer for '{query}': {base[:1200]}"

    @staticmethod
    def _tokenize_for_stream(text: str) -> list[str]:
        words = text.split(" ")
        return [(" " + word) if idx > 0 else word for idx, word in enumerate(words)]

