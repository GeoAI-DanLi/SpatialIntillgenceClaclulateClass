"""预处理管线：缺失处理、类别编码、标准化、划分。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, StandardScaler

from .config import MAX_ONEHOT_COLUMNS


class PrepError(ValueError):
    pass


@dataclass
class Prepared:
    X: pd.DataFrame
    y: np.ndarray | None
    classes: list[str] | None
    y_raw: pd.Series | None
    task: str
    dropped_rows: int
    encoder: LabelEncoder | None


def prepare_xy(
    df: pd.DataFrame, target: str | None, features: list[str] | None, task: str
) -> Prepared:
    if task in ("clustering", "reduction"):
        cols = features or [c for c in df.columns]
        cols = [c for c in cols if c in df.columns]
        if not cols:
            raise PrepError("没有可用的特征列。")
        X = df[cols].copy()
        return Prepared(X=X, y=None, classes=None, y_raw=None, task=task,
                        dropped_rows=0, encoder=None)

    if not target:
        raise PrepError("请选择目标列。")
    if target not in df.columns:
        raise PrepError(f"目标列「{target}」不在数据中。")
    cols = features or [c for c in df.columns if c != target]
    cols = [c for c in cols if c in df.columns and c != target]
    if not cols:
        raise PrepError("至少需要一个特征列。")

    sub = df[cols + [target]].copy()
    before = len(sub)
    sub = sub.dropna(subset=[target])
    dropped = before - len(sub)

    if task == "regression":
        try:
            y_num = pd.to_numeric(sub[target], errors="coerce")
        except Exception as exc:  # noqa: BLE001
            raise PrepError("回归任务的目标列必须是数值。") from exc
        if y_num.isna().any():
            raise PrepError("回归任务的目标列包含非数值或缺失值。")
        return Prepared(
            X=sub[cols], y=y_num.to_numpy(dtype=float), classes=None,
            y_raw=sub[target], task=task, dropped_rows=int(dropped), encoder=None,
        )

    enc = LabelEncoder()
    y = enc.fit_transform(sub[target].astype(str))
    if len(enc.classes_) < 2:
        raise PrepError(f"目标列只有一个类别「{enc.classes_[0]}」，无法做分类。")
    return Prepared(
        X=sub[cols], y=y, classes=[str(c) for c in enc.classes_],
        y_raw=sub[target], task=task, dropped_rows=int(dropped), encoder=enc,
    )


def split_xy(prepared: Prepared, test_size: float, seed: int):
    strat = prepared.y if prepared.task == "classification" and prepared.y is not None else None
    if strat is not None:
        counts = np.bincount(strat)
        if counts.min() < 2:
            strat = None
    return train_test_split(
        prepared.X, prepared.y, test_size=test_size, random_state=seed, stratify=strat
    )


def _cap_categories(X: pd.DataFrame, cat_cols: list[str], max_cat: int = 30) -> pd.DataFrame:
    X = X.copy()
    for c in cat_cols:
        s = X[c].astype("object")
        vc = s.value_counts()
        if len(vc) > max_cat:
            keep = set(vc.head(max_cat).index)
            X[c] = s.where(s.isin(keep), "__其他__")
    return X


def build_pipeline(
    estimator: Any,
    X: pd.DataFrame,
    scaling: str,
    missing: str,
) -> Pipeline:
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num_cols = [c for c in X.columns if c not in cat_cols]

    if len(cat_cols) > 0:
        ohe_categories = int(sum(min(X[c].nunique(dropna=True), 30) for c in cat_cols))
        if ohe_categories > MAX_ONEHOT_COLUMNS:
            raise PrepError(
                f"类别特征展开后约 {ohe_categories} 列，超过上限 {MAX_ONEHOT_COLUMNS}，请减少类别列。"
            )

    num_steps: list[tuple[str, Any]] = [
        ("impute", SimpleImputer(strategy="median" if missing == "median" else "most_frequent"))
    ]
    if scaling == "standard":
        num_steps.append(("scale", StandardScaler()))
    elif scaling == "minmax":
        num_steps.append(("scale", MinMaxScaler()))

    cat_steps: list[tuple[str, Any]] = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(("num", Pipeline(num_steps), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline(cat_steps), cat_cols))
    if not transformers:
        raise PrepError("没有可用的特征列。")

    pre = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("prep", pre), ("model", estimator)])


def feature_names_out(pipeline: Pipeline, fallback: list[str]) -> list[str]:
    try:
        pre = pipeline.named_steps["prep"]
        names = pre.get_feature_names_out()
        return [str(n) for n in names]
    except Exception:  # noqa: BLE001
        return fallback
