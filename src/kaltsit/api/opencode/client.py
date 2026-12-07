"""OpenCode (Zen / Go) on the shared OpenAI-compatible transport.

Console inference is served from ``https://opencode.ai/inference`` (pay-as-you-go)
and ``https://opencode.ai/inference/go`` (Go); both take ``/v1/chat/completions``.
One ``BRAIN_API_KEY`` works for either plan.

Go refuses requests without ``x-opencode-session`` (HTTP 400 MissingSessionID),
so each client instance carries one stable id — one client per process means one
id per conversation.
"""

from __future__ import annotations

import uuid

from kaltsit.api.chat_completions import ChatCompletionsClient


class OpenCodeClient(ChatCompletionsClient):
    label = "opencode"

    def __init__(self, base_url: str, **kwargs: object) -> None:
        super().__init__(base_url, **kwargs)  # type: ignore[arg-type]
        self.session_id = uuid.uuid4().hex

    def build_headers(self) -> dict[str, str]:
        headers = super().build_headers()
        headers["x-opencode-session"] = self.session_id
        return headers
