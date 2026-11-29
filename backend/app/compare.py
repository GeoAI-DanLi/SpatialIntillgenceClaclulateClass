"""两次实验的对照：指标差、参数差、错误样本差。"""
from __future__ import annotations

from typing import Any

from . import storage


class CompareError(ValueError):
    pass


def _wrong_set(result: dict[str, Any]) -> set[str]:
    task = (result.get("algorithm") or {}).get("task")
    full = result.get("predictions_full")
    if task != "classification" or not full:
        return set()
    out = set()
    for idx, true, pred in zip(full.get("index") or [], full.get("true") or [], full.get("pred") or []):
        if str(true) != str(pred):
            out.add(str(idx))
    return out


def _error_samples(result: dict[str, Any], indexes: set[str], limit: int = 12) -> list[dict[str, Any]]:
    full = result.get("predictions_full") or {}
    rows = []
    for idx, true, pred in zip(full.get("index") or [], full.get("true") or [], full.get("pred") or []):
        if str(idx) in indexes:
            rows.append({"index": idx, "true": true, "pred": pred})
        if len(rows) >= limit:
            break
    return rows


def compare(ids: list[str]) -> dict[str, Any]:
    if len(ids) != 2 or ids[0] == ids[1]:
        raise CompareError("请选择两次不同的实验。")
    a = storage.load_run_result(ids[0])
    b = storage.load_run_result(ids[1])
    if not a or not b:
        raise CompareError("实验记录不存在或不在当前会话中。")

    cards_a = {c["key"]: c for c in (a.get("metrics") or {}).get("cards", [])}
    cards_b = {c["key"]: c for c in (b.get("metrics") or {}).get("cards", [])}
    metrics = []
    for key in list(dict.fromkeys(list(cards_a) + list(cards_b))):
        ca, cb = cards_a.get(key), cards_b.get(key)
        va = ca.get("value") if ca else None
        vb = cb.get("value") if cb else None
        delta = (vb - va) if (va is not None and vb is not None) else None
        metrics.append({
            "key": key,
            "label": (ca or cb).get("label", key),
            "a": va,
            "b": vb,
            "delta": round(delta, 4) if delta is not None else None,
            "format": (ca or cb).get("format", "number"),
        })

    pa = (a.get("config") or {}).get("params") or {}
    pb = (b.get("config") or {}).get("params") or {}
    params = []
    for key in list(dict.fromkeys(list(pa) + list(pb))):
        params.append({
            "key": key,
            "a": pa.get(key),
            "b": pb.get(key),
            "changed": pa.get(key) != pb.get(key),
        })

    wa, wb = _wrong_set(a), _wrong_set(b)
    both_cls = ((a.get("algorithm") or {}).get("task") == "classification"
                and (b.get("algorithm") or {}).get("task") == "classification")
    errors = {
        "supported": bool(both_cls and a.get("predictions_full") and b.get("predictions_full")),
        "only_a": {"count": len(wa - wb), "samples": _error_samples(a, wa - wb)},
        "only_b": {"count": len(wb - wa), "samples": _error_samples(b, wb - wa)},
        "both_wrong": {"count": len(wa & wb), "samples": _error_samples(a, wa & wb)},
        "both_right": {"count": len(set((a.get("predictions_full") or {}).get("index") or [])) - len(wa | wb)},
    }

    return {
        "runs": [a, b],
        "metrics": metrics,
        "params": params,
        "errors": errors,
    }
