"""Every brain prompt lives in one module and nothing duplicates the text."""

from __future__ import annotations

import unittest

from kaltsit.brain import compact, persona, prompts, providers, toolbox


class TestPromptRegistry(unittest.TestCase):
    def test_every_prompt_is_present_and_non_empty(self):
        expected = {
            "persona",
            "memory_note",
            "tool_rules",
            "tool_force",
            "compaction",
            "fallback_system",
        }
        self.assertEqual(set(prompts.PROMPTS), expected)
        for name, text in prompts.PROMPTS.items():
            self.assertTrue(text.strip(), name)

    def test_get_returns_and_rejects(self):
        self.assertEqual(prompts.get("persona"), prompts.PERSONA)
        with self.assertRaises(KeyError):
            prompts.get("nope")

    def test_modules_share_the_same_strings(self):
        self.assertEqual(toolbox.INSTRUCTIONS, prompts.TOOL_RULES)
        self.assertEqual(toolbox.ALWAYS_HINT, prompts.TOOL_FORCE)
        self.assertEqual(compact.PROMPT, prompts.COMPACTION)
        self.assertEqual(providers._FALLBACK_SYSTEM, prompts.FALLBACK_SYSTEM)

    def test_system_prompt_is_built_from_the_persona_prompt(self):
        built = persona.build_system_prompt()
        self.assertTrue(built.startswith(prompts.PERSONA))
        self.assertIn(prompts.MEMORY_NOTE, built)


if __name__ == "__main__":
    unittest.main()
