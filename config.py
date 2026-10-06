from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent


def load_config(path: Path | str = ROOT / "config.yaml") -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)
