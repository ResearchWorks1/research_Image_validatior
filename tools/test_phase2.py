"""Thin wrapper: the Phase-2 tests live in the package (ai_detection_module/tests_phase2.py)
so they run identically on Colab.

    .venv\\Scripts\\python.exe tools\\test_phase2.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ai_detection_module import tests_phase2  # noqa: E402

sys.exit(1 if tests_phase2.main() else 0)
