"""Voice-clone manifest loading. Pure stdlib: data in, data out."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from kaltsit.errors import ConfigError

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class VoiceReference:
    audio: Path
    text: str


@dataclass(frozen=True)
class VoicePrompt:
    references: tuple[VoiceReference, ...]
    x_vector_only_mode: bool = True


def load_voice_prompt(manifest_path: Path) -> VoicePrompt:
    """Read a voice manifest, resolving relative paths and validating clips.

    Raises ``ConfigError`` naming every missing file, so the failure happens
    before a multi-gigabyte model download.
    """
    if not manifest_path.is_file():
        raise ConfigError(
            f"voice manifest not found: {manifest_path}\n"
            "Create it from assets/voice/kaltsit/manifest.json or set VOICE_MANIFEST."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{manifest_path} is not valid JSON: {exc}") from exc

    entries = manifest.get("references") or []
    if not entries:
        raise ConfigError(f"{manifest_path} defines no references")

    base = manifest_path.parent
    references: list[VoiceReference] = []
    missing: list[str] = []
    for index, entry in enumerate(entries):
        audio_value = entry.get("audio")
        text_value = entry.get("text")
        if not audio_value or not text_value:
            raise ConfigError(f"reference #{index} in {manifest_path} needs 'audio' and 'text'")

        audio_path = Path(audio_value).expanduser()
        if not audio_path.is_absolute():
            audio_path = base / audio_path
        if not audio_path.is_file():
            missing.append(str(audio_path))
            continue
        references.append(VoiceReference(audio=audio_path, text=text_value))

    if missing:
        raise ConfigError("missing reference audio file(s):\n  " + "\n  ".join(missing))
    if not references:
        raise ConfigError(f"no usable references in {manifest_path}")

    log.debug("Loaded %d voice reference(s) from %s", len(references), manifest_path)
    return VoicePrompt(
        references=tuple(references),
        x_vector_only_mode=bool(manifest.get("x_vector_only_mode", True)),
    )
