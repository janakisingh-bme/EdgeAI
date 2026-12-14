"""Make the repository root importable when running the test suite."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import har6  # noqa: E402,F401  (configures logging and thread limits)
