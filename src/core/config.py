"""Load settings: non-secret values from config.yaml, secrets from .env."""

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

# src/core/config.py -> project root is two folders up from src/
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    """Read config.yaml into a dict and load .env into the environment."""
    load_dotenv(PROJECT_ROOT / ".env")
    config_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_api_key(name: str = "OPENAI_API_KEY") -> str:
    """Return a secret from the environment, with a clear error if it is missing."""
    value = os.environ.get(name, "").strip()
    if not value or value.startswith("your-"):
        raise RuntimeError(
            f"{name} is not set. Copy .env.example to .env and add your key."
        )
    return value
