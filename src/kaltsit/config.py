"""The single source of truth for every setting.

One declarative table (`SETTINGS`) holds, for each setting:
    section, key, environment variable, default, type, optional aliases

Everything else is derived from it:

* ``config.toml`` — generated, human-editable overrides (``make config``)
* ``.env.example`` — generated reference of every env var (``make config``)
* ``Config.from_env()`` — resolution and coercion
* ``kaltsit --print-config`` — effective values, secrets masked

Precedence, highest first:

    process environment  >  .env file  >  config.toml  >  SETTINGS defaults

Secrets (API keys) are env-only and are never written to ``config.toml``.

The config file is ``KALTSIT_CONFIG`` or ``./config.toml``; pass ``--config`` to
override. Relative paths in the file resolve against the project root.
"""

from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kaltsit.errors import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.toml"
CONFIG_PATH_ENV = "KALTSIT_CONFIG"

BRAIN_PROVIDERS = ("gemma", "claude", "openrouter")
#: Speech engines are not bundled: register your own adapter in
#: ``kaltsit.stt.ENGINES`` / ``kaltsit.tts.ENGINES`` and add its name here.
STT_ENGINES = ("elevenlabs",)
TTS_ENGINES = ("elevenlabs",)

KINDS = ("str", "int", "float", "bool", "path")
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


@dataclass(frozen=True)
class Setting:
    """One knob: where it lives, how it is overridden, what it defaults to."""

    section: str
    key: str
    env: str
    default: Any
    kind: str
    aliases: tuple[str, ...] = ()
    secret: bool = False


#: Every setting, in documentation order. This is the reference table.
SETTINGS: tuple[Setting, ...] = (
    # -- audio -------------------------------------------------------------
    Setting("audio", "sample_rate", "SAMPLE_RATE", 16000, "int"),
    Setting("audio", "channels", "CHANNELS", 1, "int"),
    Setting("audio", "chunk_duration", "CHUNK_DURATION", 0.1, "float"),
    Setting("audio", "silence_threshold", "SILENCE_THRESHOLD", 0.009, "float"),
    Setting("audio", "silence_duration", "SILENCE_DURATION", 1.8, "float"),
    Setting("audio", "idle_timeout", "IDLE_TIMEOUT", 30.0, "float"),
    Setting("audio", "max_speech_duration", "MAX_SPEECH_DURATION", 30.0, "float"),
    Setting("audio", "warmup_duration", "WARMUP_DURATION", 2.0, "float"),
    Setting("audio", "min_speech_duration", "MIN_SPEECH_DURATION", 0.2, "float"),
    # -- stt ---------------------------------------------------------------
    Setting("stt", "engine", "STT_ENGINE", "elevenlabs", "str"),
    Setting("stt", "model", "STT_MODEL", "scribe_v1", "str"),
    Setting("stt", "api_key", "STT_API_KEY", "", "str", secret=True),
    # -- tts ---------------------------------------------------------------
    Setting("tts", "engine", "TTS_ENGINE", "elevenlabs", "str"),
    Setting("tts", "language", "TTS_LANGUAGE", "Auto", "str"),
    Setting("tts", "pipelined", "TTS_PIPELINED", True, "bool"),
    Setting("tts", "voice_id", "TTS_VOICE_ID", "", "str"),
    Setting("tts", "model", "TTS_MODEL", "eleven_multilingual_v2", "str"),
    Setting("tts", "api_key", "TTS_API_KEY", "", "str", secret=True),
    # -- memory ------------------------------------------------------------
    Setting("memory", "max_turns", "MEMORY_MAX_TURNS", 8, "int"),
    Setting("memory", "max_chars", "MEMORY_MAX_CHARS", 6000, "int"),
    # -- brain -------------------------------------------------------------
    Setting("brain", "provider", "BRAIN_CLIENT", "gemma", "str"),
    Setting("brain", "request_timeout", "REQUEST_TIMEOUT", 60.0, "float"),
    Setting("brain", "claude_model", "CLAUDE_MODEL", "claude-haiku-4-5-20251001", "str"),
    Setting("brain", "claude_max_tokens", "CLAUDE_MAX_TOKENS", 1024, "int"),
    Setting("brain", "openrouter_model", "OPENROUTER_MODEL", "poolside/laguna-xs-2.1:free", "str"),
    Setting(
        "brain",
        "gemma_base_url",
        "GEMMA_BASE_URL",
        "https://panda-fit-forcibly.ngrok-free.app",
        "str",
    ),
    Setting("brain", "gemma_model", "GEMMA_MODEL", "", "str"),
    # -- secrets (env only) ------------------------------------------------
    Setting("brain", "claude_api_key", "CLAUDE_API_KEY", "", "str", secret=True),
    Setting(
        "brain",
        "openrouter_api_key",
        "OPEN_ROUTER_API_KEY",
        "",
        "str",
        aliases=("OPENROUTER_API_KEY",),
        secret=True,
    ),
    Setting("brain", "gemma_api_key", "GEMMA_API_KEY", "", "str", secret=True),
    # -- general -----------------------------------------------------------
    Setting("general", "log_level", "LOG_LEVEL", "INFO", "str"),
    Setting("general", "data_dir", "DATA_DIR", PROJECT_ROOT / "data", "path"),
)

#: Sections that map to a dataclass. ``general`` maps to Config fields.
DATA_SECTIONS = ("audio", "stt", "tts", "memory", "brain")
SECTIONS = (*DATA_SECTIONS, "general")


# --------------------------------------------------------------------------
# Dataclasses
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int
    channels: int
    chunk_duration: float
    silence_threshold: float
    silence_duration: float
    idle_timeout: float
    max_speech_duration: float
    warmup_duration: float
    min_speech_duration: float


@dataclass(frozen=True)
class SttConfig:
    engine: str
    model: str = "scribe_v1"
    api_key: str = ""

    def require_api_key(self) -> str:
        """Credential for API-based engines; names the env var when missing."""
        if not self.api_key:
            raise ConfigError("STT_API_KEY is required for an API-based stt engine")
        return self.api_key


@dataclass(frozen=True)
class TtsConfig:
    engine: str
    language: str
    pipelined: bool
    api_key: str = ""
    model: str = "eleven_multilingual_v2"
    voice_id: str = ""

    def require_api_key(self) -> str:
        """Credential for API-based engines; names the env var when missing."""
        if not self.api_key:
            raise ConfigError("TTS_API_KEY is required for an API-based tts engine")
        return self.api_key


@dataclass(frozen=True)
class MemoryConfig:
    max_turns: int
    max_chars: int


@dataclass(frozen=True)
class BrainConfig:
    provider: str
    request_timeout: float
    claude_model: str
    claude_max_tokens: int
    openrouter_model: str
    gemma_base_url: str
    gemma_model: str
    claude_api_key: str = ""
    openrouter_api_key: str = ""
    gemma_api_key: str = ""


@dataclass(frozen=True)
class Config:
    audio: AudioConfig
    stt: SttConfig
    tts: TtsConfig
    memory: MemoryConfig
    brain: BrainConfig
    log_level: str
    data_dir: Path

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        load_env_file: bool = True,
        load_config_file: bool = True,
        config_path: str | Path | None = None,
    ) -> Config:
        values: dict[str, str] = dict(os.environ) if env is None else dict(env)
        if load_env_file:
            load_dotenv(PROJECT_ROOT / ".env", values)

        toml_data: dict[str, Any] = {}
        if load_config_file:
            path = Path(config_path) if config_path else _config_path(values)
            toml_data = load_config_toml(path)

        resolved = {
            (setting.section, setting.key): _resolve(setting, values, toml_data)
            for setting in SETTINGS
        }

        _choice(resolved, "brain", "provider", BRAIN_PROVIDERS, "BRAIN_CLIENT")
        # No bundled engines means nothing to validate until one is registered.
        if STT_ENGINES:
            _choice(resolved, "stt", "engine", STT_ENGINES, "STT_ENGINE")
        if TTS_ENGINES:
            _choice(resolved, "tts", "engine", TTS_ENGINES, "TTS_ENGINE")

        return cls(
            audio=AudioConfig(**_section(resolved, "audio")),
            stt=SttConfig(**_section(resolved, "stt")),
            tts=TtsConfig(**_section(resolved, "tts")),
            memory=MemoryConfig(**_section(resolved, "memory")),
            brain=BrainConfig(**_section(resolved, "brain")),
            log_level=str(resolved[("general", "log_level")]),
            data_dir=resolved[("general", "data_dir")],
        )


def _choice(
    resolved: dict[tuple[str, str], Any],
    section: str,
    key: str,
    allowed: tuple[str, ...],
    env: str,
) -> None:
    """Normalize a selector in place; reject names no registry knows about."""
    value = str(resolved[(section, key)]).strip().lower() or allowed[0]
    if value not in allowed:
        raise ConfigError(f"{env} / {section}.{key} must be one of {list(allowed)}, got {value!r}")
    resolved[(section, key)] = value


def _section(resolved: dict[tuple[str, str], Any], section: str) -> dict[str, Any]:
    return {
        setting.key: resolved[(section, setting.key)]
        for setting in SETTINGS
        if setting.section == section
    }


def default_config() -> Config:
    """Defaults only: no env, no .env, no config.toml."""
    return Config.from_env({}, load_env_file=False, load_config_file=False)


# --------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------
def _config_path(env: Mapping[str, str]) -> Path:
    override = str(env.get(CONFIG_PATH_ENV, "")).strip()
    return Path(override).expanduser() if override else DEFAULT_CONFIG_PATH


def _coerce(setting: Setting, raw: Any, origin: str) -> Any:
    kind = setting.kind
    label = f"{setting.env} ({setting.section}.{setting.key})"
    try:
        if kind == "str":
            return raw.strip() if isinstance(raw, str) else str(raw)
        if kind == "int":
            if isinstance(raw, bool):
                raise ValueError
            try:
                return int(raw)
            except (TypeError, ValueError):
                return int(float(raw))
        if kind == "float":
            if isinstance(raw, bool):
                raise ValueError
            return float(raw)
        if kind == "bool":
            if isinstance(raw, bool):
                return raw
            lowered = str(raw).strip().lower()
            if lowered in _TRUE:
                return True
            if lowered in _FALSE:
                return False
            raise ValueError
        if kind == "path":
            candidate = Path(str(raw)).expanduser()
            return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{label} must be a valid {kind}, got {raw!r} from {origin}") from exc
    raise ConfigError(f"unknown kind {kind!r} for {label}")


def _resolve(setting: Setting, env: Mapping[str, str], toml_data: Mapping[str, Any]) -> Any:
    for name in (setting.env, *setting.aliases):
        raw = env.get(name)
        if raw is not None and str(raw).strip() != "":
            return _coerce(setting, raw, f"environment variable {name}")

    if setting.secret:
        return setting.default

    section = toml_data.get(setting.section)
    if isinstance(section, Mapping) and setting.key in section:
        origin = f"{setting.section}.{setting.key} in config file"
        return _coerce(setting, section[setting.key], origin)

    return setting.default


def load_config_toml(path: Path) -> dict[str, Any]:
    """Read and validate a config file. Missing file means "use defaults"."""
    path = Path(path).expanduser()
    if not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path} is not valid TOML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a TOML table")

    known = {(setting.section, setting.key): setting for setting in SETTINGS}
    for section, body in data.items():
        if section not in SECTIONS:
            raise ConfigError(f"{path}: unknown section [{section}]")
        if not isinstance(body, dict):
            raise ConfigError(f"{path}: [{section}] must be a table")
        for key, value in body.items():
            setting = known.get((section, key))
            if setting is None:
                raise ConfigError(f"{path}: unknown key {section}.{key}")
            if setting.secret and str(value or "").strip():
                raise ConfigError(
                    f"{path}: {section}.{key} is a secret; set {setting.env} "
                    "in the environment or .env instead"
                )
    return data


def load_dotenv(path: Path, environ: dict[str, str]) -> dict[str, str]:
    """Load a minimal ``KEY=VALUE`` file into ``environ`` without overriding.

    Deliberately dependency-free: no python-dotenv, no shell quoting rules
    beyond stripping one layer of quotes.
    """
    if not path.is_file():
        return environ
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in environ:
            environ[key] = value
    return environ


# --------------------------------------------------------------------------
# Rendering / reference generation
# --------------------------------------------------------------------------
def _toml_value(value: Any, kind: str | None = None) -> str:
    if isinstance(value, Path):
        try:
            value = value.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            value = str(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    return json.dumps(str(value))


def render_toml() -> str:
    """The committed config file, generated from SETTINGS."""
    lines = [
        "# Kaltsit configuration.",
        "#",
        "# Edit freely: values here override the built-in defaults.",
        "# Environment variables override this file. Precedence:",
        "#     process env  >  .env  >  config.toml  >  defaults",
        "#",
        "# Regenerate with `make config` (this file is generated).",
        "# Secrets are env-only and never written here.",
        "",
    ]
    for section in SECTIONS:
        lines.append(f"[{section}]")
        for setting in SETTINGS:
            if setting.section != section or setting.secret:
                continue
            value = _toml_value(setting.default, setting.kind)
            lines.append(f"{setting.key} = {value}  # env: {setting.env}")
        secrets = [s for s in SETTINGS if s.section == section and s.secret]
        if secrets:
            lines.append(f"# env only: {', '.join(s.env for s in secrets)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_env_example() -> str:
    """A ready-to-copy .env with every override, generated from SETTINGS."""
    lines = [
        "# Kaltsit environment overrides.",
        "# Generated by `make config`; copy to .env and edit.",
        "# Anything set here wins over config.toml.",
        "",
    ]
    for section in SECTIONS:
        lines.append(f"# --- {section} " + "-" * max(0, 60 - len(section)))
        for setting in SETTINGS:
            if setting.section != section:
                continue
            value = "" if setting.secret else _toml_value(setting.default, setting.kind).strip('"')
            lines.append(f"{setting.env}={value}")
        lines.append("")
    lines.append("# Path to the config file (default: ./config.toml)")
    lines.append(f"# {CONFIG_PATH_ENV}=config.toml")
    return "\n".join(lines).rstrip() + "\n"


def describe(config: Config) -> str:
    """Effective configuration as TOML, with secrets masked."""
    lines = []
    for section in SECTIONS:
        lines.append(f"[{section}]")
        for setting in SETTINGS:
            if setting.section != section:
                continue
            if setting.section == "general":
                value = getattr(config, setting.key)
            else:
                value = getattr(getattr(config, setting.section), setting.key)
            if setting.secret:
                value = "***" if value else ""
            lines.append(f"{setting.key} = {_toml_value(value, setting.kind)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_reference_files(directory: Path | str = PROJECT_ROOT) -> tuple[Path, Path]:
    """Write config.toml and .env.example from SETTINGS."""
    target = Path(directory)
    config_path = target / "config.toml"
    env_path = target / ".env.example"
    config_path.write_text(render_toml(), encoding="utf-8")
    env_path.write_text(render_env_example(), encoding="utf-8")
    return config_path, env_path


if __name__ == "__main__":  # pragma: no cover - developer utility
    import argparse

    parser = argparse.ArgumentParser(prog="kaltsit.config", description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="generate config.toml and .env.example"
    )
    parser.add_argument("--dir", default=str(PROJECT_ROOT), help="output directory")
    parser.add_argument("--toml", action="store_true", help="print config.toml to stdout")
    parser.add_argument("--env", action="store_true", help="print .env.example to stdout")
    args = parser.parse_args()

    if args.write:
        for path in write_reference_files(args.dir):
            print(f"wrote {path}")
    elif args.toml:
        print(render_toml(), end="")
    elif args.env:
        print(render_env_example(), end="")
    else:
        parser.print_help()
