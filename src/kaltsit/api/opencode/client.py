"""OpenCode (Zen / Go) on the shared OpenAI-compatible transport.

Both tiers expose ``/v1/chat/completions``; Zen is ``https://opencode.ai/zen/v1``
and Go is ``https://opencode.ai/zen/go/v1``. One ``BRAIN_API_KEY`` works for both.
"""

from __future__ import annotations

from kaltsit.api.chat_completions import ChatCompletionsClient


class OpenCodeClient(ChatCompletionsClient):
    label = "opencode"
