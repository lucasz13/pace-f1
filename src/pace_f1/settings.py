"""Project paths and global settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
BRONZE_DIR = DATA_DIR / "bronze"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"
MANIFEST_DIR = DATA_DIR / "manifests"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

FASTF1_CACHE_DIR = RAW_DIR / "fastf1_cache"

# Canonical FastF1 session identifiers supported by this project (README §3).
SUPPORTED_SESSIONS = ["FP1", "FP2", "FP3", "Q", "S", "SS", "SQ", "R"]

# Map schedule session names (EventSchedule Session1..5) to canonical identifiers.
SESSION_NAME_TO_ID = {
    "Practice 1": "FP1",
    "Practice 2": "FP2",
    "Practice 3": "FP3",
    "Qualifying": "Q",
    "Sprint Qualifying": "SQ",
    "Sprint Shootout": "SS",
    "Sprint": "S",
    "Race": "R",
}
