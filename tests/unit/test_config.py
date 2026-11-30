"""Configuration: SETTINGS registry, TOML file, env precedence, validation."""

from __future__ import annotations

import dataclasses
import tempfile
import unittest
from pathlib import Path

from kaltsit.config import (
    BRAIN_PROVIDERS,
    CONFIG_PATH_ENV,
    DATA_SECTIONS,
    PROJECT_ROOT,
    SECTIONS,
    SETTINGS,
    AudioConfig,
    BrainConfig,
    Config,
    MemoryConfig,
    SttConfig,
    TtsConfig,
    default_config,
    describe,
    load_dotenv,
    render_env_example,
    render_toml,
)
from kaltsit.errors import ConfigError


#: Hermetic: no process env, no .env, no config.toml.
def make(env, **kwargs):
    return Config.from_env(env, load_env_file=False, load_config_file=False, **kwargs)


class TestDefaults(unittest.TestCase):
    def test_defaults(self):
        config = default_config()
        self.assertEqual(config.brain.provider, "gemma")
        self.assertEqual(config.audio.sample_rate, 16000)
        self.assertEqual(config.audio.channels, 1)
        self.assertEqual(config.memory.max_turns, 8)
        self.assertEqual(config.stt.engine, "whisper")
        self.assertEqual(config.stt.model_id, "openai/whisper-large-v3-turbo")
        self.assertEqual(config.tts.engine, "qwen")
        self.assertIn("Qwen3-TTS", config.tts.model_id)
        self.assertEqual(config.log_level, "INFO")

    def test_whitespace_env_is_treated_as_unset(self):
        self.assertEqual(make({"SAMPLE_RATE": "   "}).audio.sample_rate, 16000)

    def test_empty_secret_is_allowed(self):
        self.assertEqual(make({"CLAUDE_API_KEY": ""}).brain.claude_api_key, "")


class TestOverrides(unittest.TestCase):
    def test_provider_is_normalized(self):
        self.assertEqual(make({"BRAIN_CLIENT": " CLAUDE "}).brain.provider, "claude")

    def test_engines_are_normalized(self):
        config = make({"STT_ENGINE": " WHISPER ", "TTS_ENGINE": "Qwen"})
        self.assertEqual(config.stt.engine, "whisper")
        self.assertEqual(config.tts.engine, "qwen")

    def test_audio_tunables(self):
        config = make(
            {
                "SAMPLE_RATE": "48000",
                "SILENCE_THRESHOLD": "0.02",
                "IDLE_TIMEOUT": "5",
                "MIN_SPEECH_DURATION": "0.3",
            }
        )
        self.assertEqual(config.audio.sample_rate, 48000)
        self.assertAlmostEqual(config.audio.silence_threshold, 0.02)
        self.assertAlmostEqual(config.audio.idle_timeout, 5.0)
        self.assertAlmostEqual(config.audio.min_speech_duration, 0.3)

    def test_relative_manifest_resolves_against_project_root(self):
        config = make({"VOICE_MANIFEST": "assets/voice/x.json"})
        self.assertTrue(config.tts.voice_manifest.is_absolute())
        self.assertEqual(config.tts.voice_manifest, PROJECT_ROOT / "assets" / "voice" / "x.json")

    def test_absolute_manifest_is_kept(self):
        self.assertEqual(
            make({"VOICE_MANIFEST": "/tmp/x.json"}).tts.voice_manifest,
            Path("/tmp/x.json"),
        )

    def test_openrouter_key_aliases(self):
        self.assertEqual(make({"OPEN_ROUTER_API_KEY": "k1"}).brain.openrouter_api_key, "k1")
        self.assertEqual(make({"OPENROUTER_API_KEY": "k2"}).brain.openrouter_api_key, "k2")

    def test_primary_env_wins_over_alias(self):
        config = make({"OPEN_ROUTER_API_KEY": "primary", "OPENROUTER_API_KEY": "alias"})
        self.assertEqual(config.brain.openrouter_api_key, "primary")


class TestValidation(unittest.TestCase):
    def test_unknown_provider_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            make({"BRAIN_CLIENT": "gpt5"})
        self.assertIn("gpt5", str(ctx.exception))

    def test_unknown_engines_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            make({"STT_ENGINE": "vosk"})
        self.assertIn("vosk", str(ctx.exception))
        with self.assertRaises(ConfigError) as ctx:
            make({"TTS_ENGINE": "piper"})
        self.assertIn("piper", str(ctx.exception))

    def test_bad_int_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            make({"SAMPLE_RATE": "fast"})
        self.assertIn("SAMPLE_RATE", str(ctx.exception))

    def test_bad_bool_rejected(self):
        with self.assertRaises(ConfigError):
            make({"TTS_PIPELINED": "maybe"})

    def test_bad_float_rejected(self):
        with self.assertRaises(ConfigError):
            make({"SILENCE_THRESHOLD": "loud"})

    def test_error_names_env_key_and_config_key(self):
        with self.assertRaises(ConfigError) as ctx:
            make({"CHANNELS": "many"})
        message = str(ctx.exception)
        self.assertIn("CHANNELS", message)
        self.assertIn("audio.channels", message)


class TestDotenv(unittest.TestCase):
    def test_parses_and_strips_quotes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text(
                "# comment\nBRAIN_CLIENT=claude\nCLAUDE_API_KEY=\"secret\"\n"
                "OPENROUTER_MODEL='x/y'\n\nBROKEN_LINE\n",
                encoding="utf-8",
            )
            env: dict[str, str] = {}
            load_dotenv(path, env)
        self.assertEqual(env["BRAIN_CLIENT"], "claude")
        self.assertEqual(env["CLAUDE_API_KEY"], "secret")
        self.assertEqual(env["OPENROUTER_MODEL"], "x/y")
        self.assertNotIn("BROKEN_LINE", env)

    def test_does_not_override_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text("A=fromfile\n", encoding="utf-8")
            env = {"A": "fromprocess"}
            load_dotenv(path, env)
        self.assertEqual(env["A"], "fromprocess")

    def test_missing_file_is_noop(self):
        env: dict[str, str] = {}
        load_dotenv(Path("/nonexistent/.env"), env)
        self.assertEqual(env, {})


class TestTomlFile(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.path = self.dir / "config.toml"

    def tearDown(self):
        self._tmp.cleanup()

    def load(self, text, env=None):
        self.path.write_text(text, encoding="utf-8")
        return Config.from_env(
            env or {},
            load_env_file=False,
            load_config_file=True,
            config_path=self.path,
        )

    def test_file_overrides_defaults(self):
        config = self.load("[audio]\nsample_rate = 48000\n")
        self.assertEqual(config.audio.sample_rate, 48000)

    def test_env_beats_file(self):
        self.path.write_text("[audio]\nsample_rate = 48000\n", encoding="utf-8")
        config = Config.from_env(
            {"SAMPLE_RATE": "22050"},
            load_env_file=False,
            load_config_file=True,
            config_path=self.path,
        )
        self.assertEqual(config.audio.sample_rate, 22050)

    def test_regenerating_file_round_trips_defaults(self):
        config = self.load(render_toml())
        self.assertEqual(config, default_config())

    def test_missing_file_uses_defaults(self):
        config = Config.from_env(
            {}, load_env_file=False, load_config_file=True, config_path=self.dir / "nope.toml"
        )
        self.assertEqual(config, default_config())

    def test_relative_path_resolves_to_project_root(self):
        config = self.load('[tts]\nvoice_manifest = "assets/voice/x.json"\n')
        self.assertTrue(config.tts.voice_manifest.is_absolute())
        self.assertEqual(config.tts.voice_manifest.name, "x.json")

    def test_unknown_section_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            self.load("[nope]\nx = 1\n")
        self.assertIn("unknown section", str(ctx.exception))

    def test_unknown_key_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            self.load("[audio]\nnope = 1\n")
        self.assertIn("unknown key", str(ctx.exception))

    def test_invalid_toml_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            self.load("[audio\n")
        self.assertIn("not valid TOML", str(ctx.exception))

    def test_secret_in_file_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            self.load('[brain]\nclaude_api_key = "sk-secret"\n')
        self.assertIn("CLAUDE_API_KEY", str(ctx.exception))

    def test_empty_secret_in_file_is_allowed(self):
        config = self.load('[brain]\nclaude_api_key = ""\n')
        self.assertEqual(config.brain.claude_api_key, "")

    def test_config_path_env_var(self):
        self.path.write_text("[audio]\nsample_rate = 8000\n", encoding="utf-8")
        config = Config.from_env(
            {CONFIG_PATH_ENV: str(self.path)},
            load_env_file=False,
            load_config_file=True,
        )
        self.assertEqual(config.audio.sample_rate, 8000)


class TestRegistry(unittest.TestCase):
    def test_sections_are_valid(self):
        for setting in SETTINGS:
            self.assertIn(setting.section, SECTIONS)

    def test_kinds_are_valid(self):
        allowed = {"str", "int", "float", "bool", "path"}
        for setting in SETTINGS:
            self.assertIn(setting.kind, allowed, setting.key)

    def test_env_names_are_unique(self):
        names = [setting.env for setting in SETTINGS]
        self.assertEqual(len(names), len(set(names)))

    def test_keys_unique_within_section(self):
        pairs = [(s.section, s.key) for s in SETTINGS]
        self.assertEqual(len(pairs), len(set(pairs)))

    def test_defaults_match_kind(self):
        for setting in SETTINGS:
            if setting.kind == "int":
                self.assertIsInstance(setting.default, int, setting.key)
            elif setting.kind == "float":
                self.assertIsInstance(setting.default, float, setting.key)
            elif setting.kind == "bool":
                self.assertIsInstance(setting.default, bool, setting.key)
            elif setting.kind == "path":
                self.assertIsInstance(setting.default, Path, setting.key)
            else:
                self.assertIsInstance(setting.default, str, setting.key)

    def test_every_dataclass_field_is_configured(self):
        classes = {
            "audio": AudioConfig,
            "stt": SttConfig,
            "tts": TtsConfig,
            "memory": MemoryConfig,
            "brain": BrainConfig,
        }
        for section, cls in classes.items():
            configured = {s.key for s in SETTINGS if s.section == section}
            declared = {f.name for f in dataclasses.fields(cls)}
            self.assertEqual(configured, declared, section)

    def test_general_fields_are_configured(self):
        declared = {"log_level", "data_dir"}
        configured = {s.key for s in SETTINGS if s.section == "general"}
        self.assertEqual(configured, declared)

    def test_secrets_are_brain_keys_only(self):
        for setting in SETTINGS:
            if setting.secret:
                self.assertEqual(setting.section, "brain")
                self.assertTrue(setting.env.endswith("_API_KEY"))

    def test_data_sections_match_brain_providers(self):
        self.assertEqual(tuple(BRAIN_PROVIDERS), ("gemma", "claude", "openrouter"))
        self.assertIn("brain", DATA_SECTIONS)


class TestGeneratedFiles(unittest.TestCase):
    def test_committed_config_toml_is_up_to_date(self):
        path = Path("config.toml")
        self.assertTrue(path.is_file(), "run `make config` to generate config.toml")
        self.assertEqual(path.read_text(encoding="utf-8"), render_toml(), "run `make config`")

    def test_committed_env_example_is_up_to_date(self):
        path = Path(".env.example")
        self.assertTrue(path.is_file(), "run `make config` to generate .env.example")
        self.assertEqual(
            path.read_text(encoding="utf-8"), render_env_example(), "run `make config`"
        )

    def test_render_lists_every_non_secret_env_key(self):
        rendered = render_toml()
        for setting in SETTINGS:
            if setting.secret:
                self.assertNotIn(f"{setting.key} =", rendered)
            else:
                self.assertIn(f"# env: {setting.env}", rendered)

    def test_env_example_lists_every_key(self):
        rendered = render_env_example()
        for setting in SETTINGS:
            self.assertIn(f"{setting.env}=", rendered)

    def test_describe_masks_secrets(self):
        config = make({"CLAUDE_API_KEY": "sk-real", "BRAIN_CLIENT": "claude"})
        described = describe(config)
        self.assertNotIn("sk-real", described)
        self.assertIn('claude_api_key = "***"', described)
        self.assertIn('provider = "claude"', described)


if __name__ == "__main__":
    unittest.main()
