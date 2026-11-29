"""全局路径与常量。"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
TEMPLATE_DIR = DATA_DIR / "demo_template"
SHARES_DIR = DATA_DIR / "shares"
FRONTEND_DIST = ROOT / "frontend" / "dist"

def _env_int(name: str, default: int, low: int, high: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return max(low, min(high, value))


# 单次实验最多行数；加州房价约 2.06 万行，默认放宽到 5 万。
# 课堂机器较弱时可用环境变量调低，例如 MLSTUDIO_MAX_ROWS=30000。
MAX_ROWS = _env_int("MLSTUDIO_MAX_ROWS", 50_000, 1_000, 500_000)
MAX_COLUMNS = 200
MAX_ONEHOT_COLUMNS = 600
LEARNING_CURVE_MAX_ROWS = 3_000


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SHARES_DIR.mkdir(parents=True, exist_ok=True)


def app_mode() -> str:
    """发布形态：both（默认）/ teacher / student。

    优先级：环境变量 MLSTUDIO_MODE > data/app_mode.json。
    """
    raw = (os.getenv("MLSTUDIO_MODE") or "").strip().lower()
    if raw in ("both", "teacher", "student"):
        return raw
    path = DATA_DIR / "app_mode.json"
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            mode = str(data.get("mode", "")).strip().lower()
            if mode in ("both", "teacher", "student"):
                return mode
        except (OSError, json.JSONDecodeError):
            pass
    return "both"
