"""训练后预测：单条 / 批量。"""
from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd

from . import data, storage
from .config import MAX_ROWS
from .session import runs_dir


class PredictError(ValueError):
    pass


def _model_path(run_id: str):
    return runs_dir() / f"{run_id}.model.joblib"


def predict_schema(result: dict[str, Any]) -> dict[str, Any]:
    meta = data.load_dataset_meta(result["dataset"]["id"])
    prof = meta.get("profile") or {}
    cols = {c["name"]: c for c in prof.get("columns", [])}
    features = []
    for name in result["config"]["features"]:
        c = cols.get(name, {})
        item = {
            "name": name,
            "kind": c.get("kind", "numeric"),
            "min": c.get("min"),
            "max": c.get("max"),
            "mean": c.get("mean"),
            "unique": c.get("unique"),
            "options": [v["value"] for v in (c.get("top_values") or [])][:20],
        }
        features.append(item)
    return {
        "task": result["algorithm"]["task"],
        "features": features,
        "classes": result.get("classes") or [],
        "target": result["config"].get("target"),
        "has_model": _model_path(result["id"]).exists(),
    }


def _grade_input(df: pd.DataFrame, schema: dict[str, Any]) -> pd.DataFrame:
    missing = [f["name"] for f in schema["features"] if f["name"] not in df.columns]
    if missing:
        raise PredictError(f"缺少特征列：{'、'.join(missing)}")
    out = pd.DataFrame(index=df.index)
    for f in schema["features"]:
        name = f["name"]
        if f["kind"] == "numeric":
            values = pd.to_numeric(df[name], errors="coerce")
            out[name] = values.astype(float)
        else:
            out[name] = df[name].astype(object).where(df[name].notna(), np.nan).astype(str).replace("nan", np.nan)
    return out


def predict(run_id: str, rows: list[dict[str, Any]] | None, csv_text: str | None) -> dict[str, Any]:
    result = storage.load_run_result(run_id)
    if not result:
        raise PredictError("实验记录不存在。")
    if (result.get("algorithm") or {}).get("task") not in ("classification", "regression"):
        raise PredictError("当前只支持分类/回归模型做新样本预测。")
    path = _model_path(run_id)
    if not path.exists():
        raise PredictError("模型文件不存在（可能是旧记录）。请重新跑一次实验。")

    schema = predict_schema(result)
    if csv_text and csv_text.strip():
        df = data.parse_csv_text(csv_text)
    elif rows:
        df = pd.DataFrame(rows)
    else:
        raise PredictError("请提供一条样本或粘贴 CSV。")
    if len(df) > MAX_ROWS:
        raise PredictError(f"一次最多预测 {MAX_ROWS} 条。")
    X = _grade_input(df, schema)

    try:
        pipe = joblib.load(path)
        raw = pipe.predict(X)
    except Exception as exc:  # noqa: BLE001
        raise PredictError(f"预测失败：{type(exc).__name__}: {exc}") from exc

    task = result["algorithm"]["task"]
    classes = result.get("classes") or []
    proba = None
    if task == "classification" and hasattr(pipe, "predict_proba"):
        try:
            proba = pipe.predict_proba(X)
        except Exception:  # noqa: BLE001
            proba = None

    out = []
    for i, value in enumerate(raw):
        if task == "classification":
            label = classes[int(value)] if classes and int(value) < len(classes) else str(value)
            row = {"prediction": label}
            if proba is not None:
                row["probability"] = round(float(np.max(proba[i])), 4)
                row["probabilities"] = {
                    str(c): round(float(proba[i][j]), 4) for j, c in enumerate(classes)
                }
        else:
            row = {"prediction": round(float(value), 4)}
        out.append(row)

    return {
        "task": task,
        "columns": [f["name"] for f in schema["features"]],
        "predictions": out,
    }
