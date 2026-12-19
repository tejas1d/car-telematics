"""Settings from environment variables, with a tiny reader for the local .env file.

Passwords and laptop paths never go in the code. They live in .env (ignored by git);
.env.example lists every setting with a safe placeholder.
"""

from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(path: str | Path = ".env", override: bool = False) -> dict[str, str]:
    """Read KEY=VALUE lines from a .env file into os.environ. Missing file = nothing to do."""
    path = Path(path)
    found: dict[str, str] = {}
    if not path.exists():
        return found
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        found[key] = value
        if override or key not in os.environ:
            os.environ[key] = value
    return found


def setting(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default
