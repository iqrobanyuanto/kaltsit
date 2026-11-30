"""Gemma on the shared OpenAI-compatible transport."""

from __future__ import annotations

from kaltsit.api.chat_completions import ChatCompletionsClient


class GemmaClient(ChatCompletionsClient):
    label = "gemma"
    hint = "the default endpoint is a temporary ngrok tunnel; set BRAIN_BASE_URL"
