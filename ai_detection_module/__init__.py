"""Compatibility package for the source layout.

The implementation lives under src/ai_detection_module. This package keeps
existing imports such as ``from ai_detection_module import Config`` working.
"""

from pathlib import Path

from src.ai_detection_module import *  # noqa: F401,F403

__path__ = [str(Path(__file__).resolve().parent.parent / "src" / "ai_detection_module")]
