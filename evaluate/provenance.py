import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import transformers

from config import ROOT


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def env_record(device: str) -> dict[str, Any]:
    # Timings are only comparable within one record's `machine`; reports must never put
    # two machines' timings in the same column.
    cfg_bytes = (ROOT / "config.yaml").read_bytes()
    return {
        "git_commit": _git("rev-parse", "HEAD") or None,
        # Only tracked code counts: results/ is what the run itself writes, and untracked
        # scratch files do not change what the commit computes.
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no", "--", ".", ":!results")),
        "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "machine": f"{platform.system()} {platform.machine()} {platform.processor()}",
        "device": device,
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def write_result(name: str, payload: dict[str, Any], device: str) -> Path:
    out = ROOT / "results" / f"{name}.json"
    out.write_text(json.dumps({"env": env_record(device), **payload}, indent=2) + "\n")
    return out
