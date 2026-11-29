import logging
from typing import Any

import requests
from requests import RequestException

from app.core.config import settings

logger = logging.getLogger(__name__)


class OllamaError(Exception):
    """Exception raised when communication with Ollama fails."""


class OllamaService:
    """Client service for interacting with a local Ollama server."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int | None = None,
    ) -> None:
        default_timeout: int = getattr(
            settings, "ollama_timeout", getattr(settings, "request_timeout", 60)
        )
        self.base_url = (base_url or settings.ollama_url).rstrip("/")
        self.model = model or settings.llm_model
        self.timeout = timeout or default_timeout

    def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{endpoint}"
        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            return dict(response.json())
        except (RequestException, ValueError) as exc:
            logger.error("Ollama POST error (%s): %s", url, exc)
            raise OllamaError(f"Ollama communication failed: {exc}") from exc

    def _get(self, endpoint: str) -> dict[str, Any]:
        url = f"{self.base_url}{endpoint}"
        try:
            response = requests.get(url, timeout=self.timeout)
            response.raise_for_status()
            return dict(response.json())
        except (RequestException, ValueError) as exc:
            logger.error("Ollama GET error (%s): %s", url, exc)
            raise OllamaError(f"Ollama communication failed: {exc}") from exc

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float | None = None,
        model: str | None = None,
    ) -> str:
        default_temp: float = getattr(
            settings, "default_temperature", getattr(settings, "temperature", 0.2)
        )
        default_tokens: int = getattr(
            settings, "default_max_tokens", getattr(settings, "max_tokens", 512)
        )
        temp = temperature if temperature is not None else default_temp
        options: dict[str, Any] = {
            "num_predict": default_tokens,
            "temperature": temp,
        }
        payload: dict[str, Any] = {
            "model": model or self.model,
            "prompt": prompt,
            "stream": False,
            "options": options,
        }
        if system:
            payload["system"] = system
        data = self._post("/api/generate", payload)
        return str(data.get("response", "")).strip()

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        model: str | None = None,
    ) -> str:
        default_temp: float = getattr(
            settings, "default_temperature", getattr(settings, "temperature", 0.2)
        )
        default_tokens: int = getattr(
            settings, "default_max_tokens", getattr(settings, "max_tokens", 512)
        )
        temp = temperature if temperature is not None else default_temp
        options: dict[str, Any] = {
            "num_predict": default_tokens,
            "temperature": temp,
        }
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        data = self._post("/api/chat", payload)
        message = data.get("message")
        if isinstance(message, dict):
            return str(message.get("content", "")).strip()
        return ""

    def list_models(self) -> list[dict[str, Any]]:
        data = self._get("/api/tags")
        models = data.get("models")
        if isinstance(models, list):
            return [dict(item) for item in models if isinstance(item, dict)]
        return []

    def health_check(self) -> bool:
        try:
            self._get("/api/tags")
            return True
        except OllamaError:
            return False
