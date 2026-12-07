"""One ``/v1/chat/completions`` POST for any OpenAI-compatible endpoint.

Gemma and OpenCode both speak this shape; the subclasses only set ``label`` and
an optional ``hint`` so errors name the right thing.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any

from kaltsit import __version__
from kaltsit.api.types import Completion, Message
from kaltsit.errors import ConfigError, ProviderError

#: Gateways sit behind Cloudflare, which 403s (error code 1010) on a generic
#: urllib User-Agent, so every request identifies this client.
USER_AGENT = f"kaltsit-ai-agent/{__version__}"


class ChatCompletionsClient:
    label = "provider"
    hint = ""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str = "",
        model: str = "",
        timeout: float = 60.0,
    ) -> None:
        if not base_url:
            raise ConfigError(f"{self.label} requires a base_url (BRAIN_BASE_URL)")
        base = base_url.rstrip("/")
        # Accept both "https://host" and "https://host/v1" as the configured base.
        path = "/chat/completions" if base.endswith("/v1") else "/v1/chat/completions"
        self.url = f"{base}{path}"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def build_payload(self, messages: Sequence[Message]) -> dict[str, Any]:
        payload: dict[str, Any] = {"messages": list(messages)}
        if self.model:
            payload["model"] = self.model
        return payload

    def parse_response(self, data: dict[str, Any]) -> Completion:
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(f"{self.label} returned no choices: {str(data)[:300]}")
        choice = choices[0]
        text = ((choice.get("message") or {}).get("content") or "").strip()
        if not text:
            raise ProviderError(f"{self.label} returned an empty message")
        return Completion(
            text=text,
            model=data.get("model"),
            finish_reason=choice.get("finish_reason"),
        )

    def complete(self, messages: Sequence[Message]) -> Completion:
        """POST one request and normalize the response."""
        body = json.dumps(self.build_payload(messages)).encode("utf-8")
        request = urllib.request.Request(
            self.url, data=body, headers=self.build_headers(), method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise ProviderError(f"{self.label} API error {exc.code}: {detail}") from exc
        except Exception as exc:
            suffix = f" ({self.hint})" if self.hint else ""
            message = f"{self.label} request to {self.url} failed: {exc}{suffix}"
            raise ProviderError(message) from exc
        return self.parse_response(data)
