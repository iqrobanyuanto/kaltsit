"""Audio subsystem.

Submodules are imported explicitly by callers (``kaltsit.audio.vad``,
``kaltsit.audio.capture``, ...) so that the pure-logic modules stay importable
without numpy/sounddevice installed.
"""
