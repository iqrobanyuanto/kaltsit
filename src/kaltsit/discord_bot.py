"""Discord transport: wire :class:`ChatBridge` to discord.py.

The discord import lives inside the builder so ``--text``, tests and the voice path
never pay for it, and a missing extra produces a message that says what to install.
"""

from __future__ import annotations

import asyncio
import logging

from kaltsit.brain.providers import build_agent
from kaltsit.chat_bridge import ChatBridge
from kaltsit.config import Config
from kaltsit.errors import ConfigError, KaltsitError

log = logging.getLogger(__name__)


def build_client(config: Config):
    try:
        import discord  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise ConfigError("discord.py is not installed; run `uv sync --extra discord`") from exc

    bridge = ChatBridge(build_agent(config), config.discord)
    voice = None
    if config.discord.voice_channel_id:
        from kaltsit.discord_voice import DiscordVoice
        from kaltsit.tts import build_tts

        voice = DiscordVoice(build_tts(config), config.discord.voice_channel_id)
    intents = discord.Intents.default()
    intents.message_content = True
    client = discord.Client(intents=intents)

    @client.event
    async def on_ready() -> None:
        log.info("Discord: logged in as %s", client.user)
        if voice is not None:
            try:
                await voice.join(client)
            except KaltsitError as exc:
                log.warning("Discord voice: could not join: %s", exc)

    @client.event
    async def on_message(message) -> None:
        if not bridge.accepts(
            author_id=message.author.id,
            is_bot=message.author.bot,
            channel_id=message.channel.id,
            is_dm=message.guild is None,
        ):
            return
        log.info("Discord: %s said %r", message.author.display_name, message.content[:80])
        try:
            # The brain call blocks; keep the event loop free for heartbeats.
            async with message.channel.typing():
                chunks = await asyncio.to_thread(bridge.reply, message.content)
        except KaltsitError as exc:
            await message.channel.send(f"error: {exc}")
            return
        for chunk in chunks:
            await message.channel.send(chunk)
        if voice is not None:
            await voice.speak("\n\n".join(chunks))

    return client


def run(config: Config) -> None:
    """Blocking entry point used by ``kaltsit --discord``."""
    token = config.discord.require_token()
    build_client(config).run(token)
