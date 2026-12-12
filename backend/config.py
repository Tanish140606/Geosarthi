"""
Configuration manager for the Flood Simulator.
Loads simulation coefficients, thresholds, and data paths from YAML.
"""
from pathlib import Path
from typing import Any, Dict
import yaml

# Base directory for PBL project
PBL_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PBL_ROOT / "config" / "simulation_config.yaml"


def load_config() -> Dict[str, Any]:
    """Loads the YAML configuration file."""
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Configuration file not found at: {CONFIG_PATH}")
    
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    return config


def get_absolute_path(relative_path_str: str) -> Path:
    """Resolves a path relative to the PBL root directory."""
    return PBL_ROOT / relative_path_str
