"""只读分享：把一次实验的结果快照写到全局目录，任何人都能通过 token 打开。

不包含原始数据文件，只包含结果 JSON（图表数据、指标、解读、预测样例）。
"""
from __future__ import annotations

import json
import re
import secrets
from datetime import datetime
from typing import Any

from . import storage
from .config import SHARES_DIR, ensure_dirs

_TOKEN = re.compile(r"^[A-Za-z0-9_-]{6,40}$")


def create_share(run_id: str) -> dict[str, Any] | None:
    result = storage.load_run_result(run_id)
    if not result:
        return None
    ensure_dirs()
    token = secrets.token_urlsafe(9)
    payload = {
        "token": token,
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "result": result,
    }
    (SHARES_DIR / f"{token}.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    return {"token": token, "url": f"/#/share/{token}"}


def load_share(token: str) -> dict[str, Any] | None:
    if not _TOKEN.match(token or ""):
        return None
    path = SHARES_DIR / f"{token}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data


def share_result(token: str) -> dict[str, Any] | None:
    data = load_share(token)
    return data["result"] if data else None
