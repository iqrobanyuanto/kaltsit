"""Every LLM provider in one module.

Each class is a thin adapter: shape the messages, call the transport in
``kaltsit.api``, return the text. They live together because each is only a few
lines; the complexity (HTTP, SDKs, parsing) is in ``api/``.

Adding a provider: write one class here + a transport in ``api/``, then add the
row to ``PROVIDERS``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from kaltsit.api.claude import ClaudeClient
from kaltsit.api.gemma import GemmaClient
from kaltsit.api.openrouter import OpenRouterClient
from kaltsit.brain.agent import KaltsitAgent
from kaltsit.brain.base import Brain, Message, split_system
from kaltsit.brain.memory import ConversationMemory
from kaltsit.config import BRAIN_PROVIDERS, BrainConfig, Config
from kaltsit.errors import ConfigError

_FALLBACK_SYSTEM = "You are a helpful assistant."


class GemmaBrain:
    name = "gemma"

    def __init__(self, config: BrainConfig) -> None:
        self._client = GemmaClient(
            config.gemma_base_url,
            api_key=config.gemma_api_key,
            model=config.gemma_model,
            timeout=config.request_timeout,
        )

    def generate(self, messages: Sequence[Message]) -> str:
        return self._client.complete(messages).text


class ClaudeBrain:
    name = "claude"

    def __init__(self, config: BrainConfig) -> None:
        if not config.claude_api_key:
            raise ConfigError("CLAUDE_API_KEY is required when BRAIN_CLIENT=claude")
        self._client = ClaudeClient(
            config.claude_api_key,
            timeout=config.request_timeout,
            max_retries=2,
        )
        self._model = config.claude_model
        self._max_tokens = config.claude_max_tokens

    def generate(self, messages: Sequence[Message]) -> str:
        system, conversation = split_system(messages)
        return self._client.complete(
            conversation,
            system=system or _FALLBACK_SYSTEM,
            model=self._model,
            max_tokens=self._max_tokens,
        ).text


class OpenRouterBrain:
    name = "openrouter"

    def __init__(self, config: BrainConfig) -> None:
        if not config.openrouter_api_key:
            raise ConfigError("OPEN_ROUTER_API_KEY is required when BRAIN_CLIENT=openrouter")
        self._client = OpenRouterClient(config.openrouter_api_key)
        self._model = config.openrouter_model

    def generate(self, messages: Sequence[Message]) -> str:
        return self._client.complete(messages, model=self._model).text


PROVIDERS: dict[str, Callable[[BrainConfig], Brain]] = {
    "gemma": GemmaBrain,
    "claude": ClaudeBrain,
    "openrouter": OpenRouterBrain,
}

assert tuple(PROVIDERS) == BRAIN_PROVIDERS, "provider registry and config disagree"


def build_brain(config: Config, provider: str | None = None) -> Brain:
    """Instantiate the configured brain, failing loudly on unknown names."""
    name = (provider or config.brain.provider or "gemma").strip().lower()
    if name not in PROVIDERS:
        raise ConfigError(f"unknown brain provider {name!r}; choose from {sorted(PROVIDERS)}")
    return PROVIDERS[name](config.brain)


def build_agent(config: Config, provider: str | None = None) -> KaltsitAgent:
    memory = ConversationMemory(
        max_turns=config.memory.max_turns,
        max_chars=config.memory.max_chars,
    )
    return KaltsitAgent(build_brain(config, provider), memory)
