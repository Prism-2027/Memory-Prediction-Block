"""engine.py — Compatibility facade re-exporting the modular `core` package.

All application entrypoints (`UI.py`, `api.py`, `feedback_listener.py`) can
import cleanly from either `core.*` or `engine`.
"""

from core import *  # noqa: F401, F403
from core.db import _build_draft_message  # noqa: F401
from core.memory_updates import (  # noqa: F401
    _classify_episode_for_value,
    _recalculate_relationship_and_values,
)
from core.predictor import _offline_heuristic_labeler  # noqa: F401
