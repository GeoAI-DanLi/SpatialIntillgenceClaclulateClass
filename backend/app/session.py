"""浏览器会话隔离：每个学生（每个浏览器）一份独立的数据与实验记录。

局域网部署时，40 个学生同时访问同一台教师机，如果共用一份 SQLite 与目录，
历史记录会互相串台。这里用 HttpOnly Cookie 标记会话，把数据落到
data/sessions/<sid>/ 下；首次访问时若存在 demo_template，会复制一份示例记录。
"""
from __future__ import annotations

import contextvars
import re
import secrets
import shutil
import threading
from pathlib import Path

from .config import DATA_DIR, TEMPLATE_DIR

_VALID = re.compile(r"^s[0-9a-f]{16}$")
_current: contextvars.ContextVar[str] = contextvars.ContextVar("mlstudio_session", default="local")
_lock = threading.Lock()


def current_session() -> str:
    return _current.get()


def set_current(session_id: str) -> None:
    _current.set(session_id)


def new_session_id() -> str:
    return "s" + secrets.token_hex(8)


def is_valid(session_id: str | None) -> bool:
    return bool(session_id) and bool(_VALID.match(str(session_id)))


def session_root(session_id: str | None = None) -> Path:
    sid = session_id or current_session()
    if not is_valid(sid):
        return DATA_DIR / "local"
    return DATA_DIR / "sessions" / sid


def ensure_session(session_id: str | None = None) -> Path:
    sid = session_id or current_session()
    root = session_root(sid)
    if root.exists():
        for sub in ("datasets", "runs"):
            (root / sub).mkdir(exist_ok=True)
        return root

    with _lock:
        if root.exists():
            return root
        root.parent.mkdir(parents=True, exist_ok=True)
        if is_valid(sid) and TEMPLATE_DIR.exists():
            shutil.copytree(TEMPLATE_DIR, root)
        else:
            root.mkdir(parents=True, exist_ok=True)
        for sub in ("datasets", "runs"):
            (root / sub).mkdir(exist_ok=True)
    return root


def datasets_dir() -> Path:
    return ensure_session() / "datasets"


def runs_dir() -> Path:
    return ensure_session() / "runs"


def db_path() -> Path:
    return ensure_session() / "app.db"
