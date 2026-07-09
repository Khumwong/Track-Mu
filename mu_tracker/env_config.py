"""Tiny .env reader for optional site-specific defaults (e.g. the DAQ
run-log server's SSH host/path), so those values live in a gitignored
.env file instead of being hardcoded in source. Deliberately dependency-free
(no python-dotenv) since this is the only setting that needs it."""

import os

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_env_defaults():
    """Parse KEY=VALUE lines from .env in the project root, if present."""
    env_path = os.path.join(_PROJECT_ROOT, ".env")
    values = {}
    if os.path.exists(env_path):
        with open(env_path) as fp:
            for line in fp:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                values[key.strip()] = val.strip()
    return values
