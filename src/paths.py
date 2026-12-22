"""
Global project path file
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]   # src/paths.py -> repo root
DATA_DIR = PROJECT_ROOT / "data"
CONFIG_DIR = PROJECT_ROOT / "config"
EQUITY_UNIVERSES_FILE = CONFIG_DIR / "equity_universes.yaml"
MACRO_UNIVERSES_FILE = CONFIG_DIR / "macro_universes.yaml"
ENV_FILE = PROJECT_ROOT / ".env"
RESEARCH_DIR = DATA_DIR / "research"
PRODUCTION_DIR = DATA_DIR / "production"
UNIVERSE_DIR = PRODUCTION_DIR / "universe"
UNIVERSE_RAW_DIR = UNIVERSE_DIR / "raw"