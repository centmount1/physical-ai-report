"""Point third-party caches (torch hub, Hugging Face, matplotlib) into the project folder.

Mac 本体を汚さないため、モデルの重みなどのキャッシュをプロジェクト内の `.cache/` に置く。
Hugging Face は import 時に環境変数を読むので、パッケージの import 直後（__init__）に呼ぶ。
"""

from __future__ import annotations

import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_root() -> Path:
    """Return the repository root if running from a checkout, else the current directory."""
    if (_PROJECT_ROOT / "pyproject.toml").exists():
        return _PROJECT_ROOT
    return Path.cwd()


def configure_local_caches(root: Path | None = None) -> Path:
    """Set cache-related environment variables to folders under `<root>/.cache` unless already set."""
    base = (root or project_root()) / ".cache"
    defaults = {
        "TORCH_HOME": base / "torch",
        "HF_HOME": base / "huggingface",
        "MPLCONFIGDIR": base / "matplotlib",
    }
    for key, path in defaults.items():
        if key not in os.environ:
            path.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(path)
    return base
