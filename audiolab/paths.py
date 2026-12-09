"""Where Audio Lab keeps its files: everything lives inside the project folder."""

from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
RECORDINGS = PROJECT / "recordings"
PICTURES = PROJECT / "pictures"
SPOOFS = PROJECT / "spoofs"         # rooms the spoof generator has learned
SETTINGS_FILE = PROJECT / "settings.ini"
MODELS = PROJECT / "models"
