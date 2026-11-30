"""Provider registry and dispatch: unknown names fail clearly, adapters are thin."""

from __future__ import annotations

import importlib.util
import unittest
from unittest import mock

from kaltsit.brain.providers import PROVIDERS, build_agent, build_brain
from kaltsit.config import BRAIN_PROVIDERS, Config
from kaltsit.errors import ConfigError


class TestProviders(unittest.TestCase):
    def test_registry_matches_config(self):
        self.assertEqual(tuple(PROVIDERS), BRAIN_PROVIDERS)

    def test_registry_has_all_expected_names(self):
        self.assertEqual(set(PROVIDERS), {"gemma", "claude", "openrouter"})

    def test_default_provider_builds_without_credentials(self):
        # Gemma needs no SDK import or API key at construction time.
        brain = build_brain(Config.from_env({}, load_env_file=False, load_config_file=False))
        self.assertEqual(brain.name, "gemma")

    def test_missing_provider_sdk_raises_importerror(self):
        # Simulate the SDK not being installed: None in sys.modules makes
        # `from anthropic import Anthropic` raise ImportError.
        config = Config.from_env(
            {"CLAUDE_API_KEY": "key"}, load_env_file=False, load_config_file=False
        )
        with mock.patch.dict("sys.modules", {"anthropic": None}):
            with self.assertRaises(ImportError):
                build_brain(config, "claude")

    @unittest.skipUnless(
        importlib.util.find_spec("anthropic") is not None, "anthropic not installed"
    )
    def test_provider_override_selects_claude(self):
        config = Config.from_env(
            {"CLAUDE_API_KEY": "key"}, load_env_file=False, load_config_file=False
        )
        self.assertEqual(build_brain(config, "claude").name, "claude")

    def test_unknown_provider_raises(self):
        config = Config.from_env({}, load_env_file=False, load_config_file=False)
        with self.assertRaises(ConfigError) as ctx:
            build_brain(config, "gpt5")
        self.assertIn("gpt5", str(ctx.exception))

    def test_missing_credentials_raise_config_error(self):
        config = Config.from_env(
            {"BRAIN_CLIENT": "claude"}, load_env_file=False, load_config_file=False
        )
        with self.assertRaises(ConfigError) as ctx:
            build_brain(config)
        self.assertIn("CLAUDE_API_KEY", str(ctx.exception))

    def test_build_agent_wires_memory_from_config(self):
        config = Config.from_env(
            {"MEMORY_MAX_TURNS": "3", "MEMORY_MAX_CHARS": "500"},
            load_env_file=False,
        )
        agent = build_agent(config)
        self.assertEqual(agent.memory.max_turns, 3)
        self.assertEqual(agent.memory.max_chars, 500)
        self.assertEqual(agent.brain.name, "gemma")


if __name__ == "__main__":
    unittest.main()
