"""Test script for master paths"""

from src.paths import PROJECT_ROOT, EQUITY_UNIVERSES_FILE

def test_paths_point_into_the_repo():
    assert (PROJECT_ROOT / "src" / "paths.py").exists()
    assert EQUITY_UNIVERSES_FILE.exists()