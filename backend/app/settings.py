"""大模型配置：保存在 data/settings.json，环境变量作为兜底。

只存本机，不上传；API Key 在接口返回时始终脱敏。
"""
from __future__ import annotations

import json
import os
from typing import Any

from .config import DATA_DIR

STORE = DATA_DIR / "settings.json"

DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "base_url": "https://api.deepseek.com/v1",
    "model": "deepseek-chat",
    "temperature": 0.3,
    "max_tokens": 700,
    "api_key": "",
}

ALLOWED = {"enabled", "base_url", "model", "temperature", "max_tokens", "api_key"}


def _read_file() -> dict[str, Any]:
    if not STORE.exists():
        return {}
    try:
        data = json.loads(STORE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _mask(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "****"
    return f"{key[:4]}****{key[-4:]}"


def load() -> dict[str, Any]:
    """文件优先，缺失项回落到环境变量，再回落到默认值。"""
    saved = _read_file()
    cfg: dict[str, Any] = {}
    cfg["enabled"] = bool(saved.get("enabled", DEFAULTS["enabled"]))

    base = str(saved.get("base_url") or "").strip()
    if not base:
        base = (os.getenv("OPENAI_BASE_URL") or "").strip()
    cfg["base_url"] = (base or DEFAULTS["base_url"]).rstrip("/")

    model = str(saved.get("model") or "").strip()
    if not model:
        model = (os.getenv("OPENAI_MODEL") or "").strip()
    cfg["model"] = model or DEFAULTS["model"]

    key = str(saved.get("api_key") or "").strip()
    if not key:
        key = (os.getenv("OPENAI_API_KEY") or "").strip()
    cfg["api_key"] = key

    try:
        cfg["temperature"] = float(saved.get("temperature", DEFAULTS["temperature"]))
    except (TypeError, ValueError):
        cfg["temperature"] = DEFAULTS["temperature"]
    try:
        cfg["max_tokens"] = int(saved.get("max_tokens", DEFAULTS["max_tokens"]))
    except (TypeError, ValueError):
        cfg["max_tokens"] = DEFAULTS["max_tokens"]

    cfg["_source"] = "file" if saved.get("api_key") else ("env" if key else "none")
    return cfg


def is_configured(cfg: dict[str, Any] | None = None) -> bool:
    cfg = cfg or load()
    return bool(cfg.get("enabled") and cfg.get("api_key") and cfg.get("base_url"))


def save(patch: dict[str, Any]) -> dict[str, Any]:
    saved = _read_file()
    if patch.get("clear_key"):
        saved.pop("api_key", None)
    for k, v in patch.items():
        if k not in ALLOWED:
            continue
        if k == "api_key":
            v = str(v or "").strip()
            if v:
                saved["api_key"] = v
            continue
        if k == "enabled":
            saved["enabled"] = bool(v)
        elif k == "temperature":
            saved["temperature"] = max(0.0, min(1.5, float(v)))
        elif k == "max_tokens":
            saved["max_tokens"] = max(64, min(4000, int(v)))
        elif k == "base_url":
            saved["base_url"] = str(v or "").strip().rstrip("/")
        elif k == "model":
            saved["model"] = str(v or "").strip()
    STORE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STORE.with_suffix(".tmp")
    tmp.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STORE)
    return public()


def public() -> dict[str, Any]:
    cfg = load()
    return {
        "enabled": cfg["enabled"],
        "base_url": cfg["base_url"],
        "model": cfg["model"],
        "temperature": cfg["temperature"],
        "max_tokens": cfg["max_tokens"],
        "has_key": bool(cfg["api_key"]),
        "key_hint": _mask(cfg["api_key"]),
        "source": cfg["_source"],
        "configured": is_configured(cfg),
    }


def chat_endpoint(base_url: str) -> str:
    base = (base_url or "").rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"
