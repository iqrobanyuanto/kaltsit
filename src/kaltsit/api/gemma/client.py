"""A single ``/v1/chat/completions`` POST, with no knowledge of prompts or memory."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import aiohttp

from kaltsit.api.types import Completion, Message
from kaltsit.async_runner import run
from kaltsit.errors import ConfigError, ProviderError


class GemmaClient:
    def __init__(
        self,
        base_url: str,
        *,
        api_key: str = "",
        model: str = "",
        timeout: float = 60.0,
    ) -> None:
        if not base_url:
            raise ConfigError("GemmaClient requires a base_url (GEMMA_BASE_URL)")
        self.url = f"{base_url.rstrip('/')}/v1/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def build_payload(self, messages: Sequence[Message]) -> dict[str, Any]:
        payload: dict[str, Any] = {"messages": list(messages)}
        if self.model:
            payload["model"] = self.model
        return payload

    @staticmethod
    def parse_response(data: dict[str, Any]) -> Completion:
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(f"gemma returned no choices: {str(data)[:300]}")
        choice = choices[0]
        text = ((choice.get("message") or {}).get("content") or "").strip()
        if not text:
            raise ProviderError("gemma returned an empty message")
        return Completion(
            text=text,
            model=data.get("model"),
            finish_reason=choice.get("finish_reason"),
        )

    async def acomplete(self, messages: Sequence[Message]) -> Completion:
        """Async request."""
        timeout = aiohttp.ClientTimeout(total=self.timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                self.url,
                json=self.build_payload(messages),
                headers=self.build_headers(),
            ) as response:
                if response.status != 200:
                    body = await response.text()
                    raise ProviderError(f"gemma API error {response.status}: {body[:500]}")
                data = await response.json()
        return self.parse_response(data)

    def complete(self, messages: Sequence[Message]) -> Completion:
        """Sync bridge over ``acomplete`` for callers on the main thread."""
        try:
            return run(self.acomplete(messages))
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(
                f"gemma request to {self.url} failed: {exc} "
                "(the default endpoint is a temporary ngrok tunnel; set GEMMA_BASE_URL)"
            ) from exc
