"""Lets pytest import prediction_block / scripts from the project root."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
