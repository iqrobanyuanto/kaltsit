"""Outbound API transports.

One subpackage per external service. Each module here does exactly one thing:
send a request and return plain Python data (or raise ``ProviderError``).

What belongs here: credentials, URLs, timeouts, retries, SDK/HTTP calls,
response parsing, error translation.

What does not: persona, memory, message shaping, provider selection. That is the
``kaltsit.brain`` layer's job.

Submodules are imported explicitly so that an unused provider's SDK is never
loaded (and so importing ``kaltsit.api`` needs no third-party packages).
"""
