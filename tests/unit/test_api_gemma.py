"""Gemma transport: URL/payload/header construction and response parsing.

No aiohttp needed: the HTTP import lives inside ``acomplete``.
"""

from __future__ import annotations

import unittest

from kaltsit.api.gemma import GemmaClient
from kaltsit.errors import ConfigError, ProviderError


class TestGemmaClient(unittest.TestCase):
    def test_url_construction_strips_trailing_slash(self):
        client = GemmaClient("https://example.test/")
        self.assertEqual(client.url, "https://example.test/v1/chat/completions")

    def test_missing_base_url_rejected(self):
        with self.assertRaises(ConfigError):
            GemmaClient("")

    def test_headers_without_key(self):
        self.assertEqual(
            GemmaClient("https://x").build_headers(),
            {"Content-Type": "application/json"},
        )

    def test_headers_with_key(self):
        headers = GemmaClient("https://x", api_key="secret").build_headers()
        self.assertEqual(headers["Authorization"], "Bearer secret")

    def test_payload_omits_empty_model(self):
        payload = GemmaClient("https://x").build_payload([{"role": "user", "content": "hi"}])
        self.assertEqual(payload, {"messages": [{"role": "user", "content": "hi"}]})

    def test_payload_includes_model_when_set(self):
        payload = GemmaClient("https://x", model="gemma-4b").build_payload([])
        self.assertEqual(payload["model"], "gemma-4b")

    def test_parse_response(self):
        completion = GemmaClient.parse_response(
            {
                "model": "gemma-4b",
                "choices": [{"message": {"content": "  hello  "}, "finish_reason": "stop"}],
            }
        )
        self.assertEqual(completion.text, "hello")
        self.assertEqual(completion.model, "gemma-4b")
        self.assertEqual(completion.finish_reason, "stop")

    def test_parse_no_choices_raises(self):
        with self.assertRaises(ProviderError):
            GemmaClient.parse_response({"choices": []})

    def test_parse_empty_content_raises(self):
        with self.assertRaises(ProviderError):
            GemmaClient.parse_response({"choices": [{"message": {"content": "   "}}]})

    def test_parse_missing_message_raises(self):
        with self.assertRaises(ProviderError):
            GemmaClient.parse_response({"choices": [{}]})


if __name__ == "__main__":
    unittest.main()
