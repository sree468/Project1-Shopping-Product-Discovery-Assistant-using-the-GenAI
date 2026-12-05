"""Google Gemini API wrapper built on the official google-genai SDK."""

import json
import os
from typing import Any, Iterator

from google import genai
from google.genai import types

from src.config import DEFAULT_GEMINI_MODEL, DEFAULT_JUDGE_MODEL, GEMINI_EMBEDDING_MODEL
from src.prompts import LLM_JUDGE_PROMPT, SYSTEM_INSTRUCTION


class GeminiClientWrapper:
    """Thin, testable wrapper over google-genai for generation, streaming, embeddings, and LLM-judge."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_GEMINI_MODEL,
        judge_model: str = DEFAULT_JUDGE_MODEL,
        embedding_model: str = GEMINI_EMBEDDING_MODEL,
    ):
        self.api_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        if self.api_key == "your_gemini_api_key_here":
            self.api_key = ""
        self.model = model
        self.judge_model = judge_model
        self.embedding_model = embedding_model
        if self.api_key:
            # Vertex AI Express API keys start with "AQ."; AI Studio keys start with "AIza"
            use_vertex = self.api_key.startswith("AQ.")
            self._client = genai.Client(api_key=self.api_key, vertexai=use_vertex)
        else:
            self._client = None

    @property
    def is_configured(self) -> bool:
        return self._client is not None

    def _generation_config(self, temperature: float = 0.2) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=temperature,
            max_output_tokens=1024,
            safety_settings=[
                types.SafetySetting(
                    category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                    threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                ),
                types.SafetySetting(
                    category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                    threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                ),
                types.SafetySetting(
                    category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                    threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                ),
            ],
        )

    def generate_response(self, prompt: str, temperature: float = 0.2, model_override: str | None = None) -> str:
        """Generates a complete response using Google Gemini."""
        if not self._client:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        response = self._client.models.generate_content(
            model=model_override or self.model,
            contents=prompt,
            config=self._generation_config(temperature=temperature),
        )
        return (response.text or "").strip()

    def stream_response(
        self,
        prompt: str,
        temperature: float = 0.2,
        model_override: str | None = None,
    ) -> Iterator[str]:
        """Streams token chunks from Google Gemini for st.write_stream."""
        if not self._client:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        for chunk in self._client.models.generate_content_stream(
            model=model_override or self.model,
            contents=prompt,
            config=self._generation_config(temperature=temperature),
        ):
            if chunk.text:
                yield chunk.text

    def embed_texts(self, texts: list[str], batch_size: int = 100) -> list[list[float]]:
        """Generates dense embeddings via Gemini gemini-embedding-001."""
        if not self._client:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            res = self._client.models.embed_content(
                model=self.embedding_model,
                contents=batch,
            )
            for emb in res.embeddings:
                vectors.append(list(emb.values))
        return vectors

    def judge_response(
        self,
        query: str,
        intent: str,
        catalog_context: str,
        response_text: str,
    ) -> dict[str, Any]:
        """Runs Gemini as an LLM-as-a-Judge returning structured evaluation JSON."""
        if not self._client:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        prompt = LLM_JUDGE_PROMPT.format(
            query=query,
            intent=intent,
            catalog_context=catalog_context,
            response=response_text,
        )
        result = self._client.models.generate_content(
            model=self.judge_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        raw = (result.text or "{}").strip()
        return json.loads(raw)
