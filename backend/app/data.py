"""数据层：解析、画像、内置数据集、合成数据、落盘。"""
from __future__ import annotations

import base64
import csv
import io
import json
import re
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn import datasets as skds

from .config import MAX_COLUMNS, MAX_ROWS
from .session import datasets_dir

TARGET_HINTS = (
    "target", "label", "class", "species", "y", "diagnosis", "survived",
    "price", "score", "outcome", "label_name", "类别", "标签", "目标",
)


class DataError(ValueError):
    """数据相关错误，消息直接展示给学生。"""


# ---------------------------------------------------------------- 解析

def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "gb18030", "utf-16", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise DataError("无法识别文件编码，请另存为 UTF-8 或 GBK 编码的 CSV。")


def parse_csv_text(text: str) -> pd.DataFrame:
    text = text.strip("\ufeff\r\n ")
    if not text:
        raise DataError("数据是空的。")
    sample = text[:4096]
    sep = ","
    try:
        sep = csv.Sniffer().sniff(sample, delimiters=",\t;|").delimiter
    except csv.Error:
        if "\t" in sample:
            sep = "\t"
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, skipinitialspace=True, engine="python")
    except Exception as exc:  # noqa: BLE001
        raise DataError(f"CSV 解析失败：{exc}") from exc
    return _clean(df)


def parse_bytes(filename: str, raw: bytes) -> pd.DataFrame:
    lower = filename.lower()
    if lower.endswith((".xlsx", ".xlsm", ".xls")):
        if lower.endswith(".xls"):
            raise DataError("暂不支持旧版 .xls，请在 Excel 中另存为 .xlsx。")
        try:
            df = pd.read_excel(io.BytesIO(raw), sheet_name=0, engine="openpyxl")
        except Exception as exc:  # noqa: BLE001
            raise DataError(f"Excel 读取失败：{exc}") from exc
        return _clean(df)
    return parse_csv_text(_decode(raw))


def parse_table(columns: list[str], rows: list[list[Any]]) -> pd.DataFrame:
    if not columns:
        raise DataError("至少需要一列。")
    norm_rows = []
    for row in rows:
        if len(row) < len(columns):
            row = list(row) + [None] * (len(columns) - len(row))
        norm_rows.append(row[: len(columns)])
    df = pd.DataFrame(norm_rows, columns=columns)
    df = df.replace({"": None})
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="ignore")
    return _clean(df)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise DataError("数据为空（0 行）。")
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    if df.empty:
        raise DataError("清洗后没有有效数据。")

    seen: dict[str, int] = {}
    cols: list[str] = []
    for i, c in enumerate(df.columns):
        name = str(c).strip().replace("\n", " ")
        if not name or name.lower().startswith("unnamed"):
            name = f"列{i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        cols.append(name)
    df.columns = cols

    if len(df) > MAX_ROWS:
        raise DataError(
            f"数据有 {len(df)} 行，超过上限 {MAX_ROWS} 行；请先抽样或聚合，"
            "或用环境变量 MLSTUDIO_MAX_ROWS 调高上限。"
        )
    if len(df.columns) > MAX_COLUMNS:
        raise DataError(f"数据有 {len(df.columns)} 列，超过上限 {MAX_COLUMNS} 列。")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- 画像

def _py(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        v = float(value)
        return None if np.isnan(v) else round(v, 6)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def profile(df: pd.DataFrame) -> dict[str, Any]:
    columns = []
    for name in df.columns:
        s = df[name]
        missing = int(s.isna().sum())
        non_null = s.dropna()
        unique = int(non_null.nunique())
        is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        info: dict[str, Any] = {
            "name": name,
            "kind": "numeric" if is_num else "categorical",
            "dtype": str(s.dtype),
            "missing": missing,
            "missing_ratio": round(missing / max(len(df), 1), 4),
            "unique": unique,
            "samples": [_py(v) for v in non_null.head(4).tolist()],
        }
        if is_num and len(non_null):
            info.update(
                min=_py(non_null.min()),
                max=_py(non_null.max()),
                mean=_py(non_null.mean()),
                std=_py(non_null.std(ddof=0)),
            )
        elif len(non_null):
            counts = non_null.astype(str).value_counts().head(5)
            info["top_values"] = [{"value": str(k), "count": int(v)} for k, v in counts.items()]
        if unique <= 1:
            info["constant"] = True
        columns.append(info)

    preview = {
        "columns": [str(c) for c in df.columns],
        "rows": [[_py(v) for v in row] for row in df.head(40).itertuples(index=False, name=None)],
    }
    return {
        "n_rows": int(len(df)),
        "n_cols": int(len(df.columns)),
        "duplicates": int(df.duplicated().sum()),
        "columns": columns,
        "preview": preview,
    }


def suggest_target(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        if str(c).strip().lower() in TARGET_HINTS:
            return str(c)
    return str(df.columns[-1]) if len(df.columns) > 1 else None


def infer_task(df: pd.DataFrame, target: str) -> str:
    if target not in df.columns:
        raise DataError(f"目标列「{target}」不存在。")
    s = df[target]
    if pd.api.types.is_numeric_dtype(s):
        uniq = s.nunique()
        if uniq <= 12:
            return "classification"
        return "regression"
    if s.nunique() <= 30:
        return "classification"
    raise DataError(f"目标列「{target}」是文本且取值过多（{s.nunique()} 个），不像分类标签。")


# ---------------------------------------------------------------- 存储

def save_dataset(df: pd.DataFrame, name: str, source: str) -> dict[str, Any]:
    dataset_id = "ds_" + uuid.uuid4().hex[:10]
    folder = datasets_dir()
    path = folder / f"{dataset_id}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    meta = {
        "id": dataset_id,
        "name": name,
        "source": source,
        "path": str(path),
        "created_at": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    prof = profile(df)
    meta["profile"] = prof
    (folder / f"{dataset_id}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def load_dataset_frame(dataset_id: str) -> pd.DataFrame:
    path = datasets_dir() / f"{dataset_id}.csv"
    if not path.exists():
        raise DataError("数据集不存在或已被删除。")
    return pd.read_csv(path)


def load_dataset_meta(dataset_id: str) -> dict[str, Any]:
    path = datasets_dir() / f"{dataset_id}.json"
    if not path.exists():
        raise DataError("数据集不存在或已被删除。")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 内置数据

SAMPLES: list[dict[str, Any]] = [
    {
        "key": "iris", "name": "鸢尾花 Iris", "task": "classification",
        "description": "150 朵花，4 个测量特征，3 个品种。教学界的“Hello World”，类别线性可分度高。",
        "target": "species",
    },
    {
        "key": "wine", "name": "葡萄酒 Wine", "task": "classification",
        "description": "178 个酒样本，13 个化学成分特征，3 个产地。特征量纲差异大，适合讲标准化。",
        "target": "class",
    },
    {
        "key": "breast_cancer", "name": "乳腺癌诊断", "task": "classification",
        "description": "569 个细胞核测量样本，30 维特征，良/恶性二分类，类别比例约 6:4。",
        "target": "diagnosis",
    },
    {
        "key": "digits", "name": "手写数字", "task": "classification",
        "description": "1797 张 8×8 手写数字图，64 维像素特征，10 个类别。高维小样本的典型。",
        "target": "digit",
    },
    {
        "key": "diabetes", "name": "糖尿病进展", "task": "regression",
        "description": "442 位患者，10 个生理指标，预测一年后疾病进展指标（连续值）。",
        "target": "disease_progression",
    },
]


def load_sample(key: str) -> pd.DataFrame:
    if key == "iris":
        d = skds.load_iris(as_frame=True)
        df = d.frame.copy().drop(columns=["target"])
        df["species"] = d.target_names[d.target].astype(str)
        return df
    if key == "wine":
        d = skds.load_wine(as_frame=True)
        df = d.frame.copy().drop(columns=["target"])
        df["class"] = d.target.map(dict(enumerate(d.target_names))).astype(str)
        return df
    if key == "breast_cancer":
        d = skds.load_breast_cancer(as_frame=True)
        df = d.frame.copy().drop(columns=["target"])
        df["diagnosis"] = d.target.map({0: "malignant", 1: "benign"})
        return df
    if key == "digits":
        d = skds.load_digits(as_frame=True)
        df = d.frame.copy().drop(columns=["target"])
        df["digit"] = d.target.astype(int)
        return df
    if key == "diabetes":
        d = skds.load_diabetes(as_frame=True)
        df = d.frame.copy()
        df = df.rename(columns={"target": "disease_progression"})
        return df
    raise DataError(f"未知的内置数据集：{key}")


# ---------------------------------------------------------------- 合成数据

SYNTHETIC_PRESETS: list[dict[str, Any]] = [
    {
        "key": "blobs", "name": "分团数据", "task": "classification",
        "description": "n 个高斯团，团之间分得很开。用来讲 KNN、K-Means 的“理想情况”。",
    },
    {
        "key": "moons", "name": "双月牙", "task": "classification",
        "description": "两个交错的月牙。线性模型很难分开，用来对比线性与非线性模型。",
    },
    {
        "key": "circles", "name": "同心圆", "task": "classification",
        "description": "大圆套小圆。不经核方法或树模型几乎分不开。",
    },
    {
        "key": "imbalanced", "name": "类别不平衡", "task": "classification",
        "description": "约 95% 负类、5% 正类。用来看清“准确率 95% 但其实什么都没学到”。",
    },
    {
        "key": "leaky", "name": "带泄漏特征", "task": "classification",
        "description": "额外塞入一列与标签几乎完全相关的“作弊特征”。用来讲数据泄漏。",
    },
    {
        "key": "regression_linear", "name": "线性回归数据", "task": "regression",
        "description": "目标值是特征的线性组合加噪声。",
    },
    {
        "key": "regression_nonlinear", "name": "非线性回归数据", "task": "regression",
        "description": "目标值含正弦、平方项。线性模型会欠拟合，树模型能拟合但外推差。",
    },
    {
        "key": "clusters", "name": "聚类数据", "task": "clustering",
        "description": "不同密度与大小的团，用来对比 K-Means、层次聚类与 DBSCAN。",
    },
]


def make_synthetic(
    preset: str, n_samples: int, n_features: int, n_classes: int, noise: float, seed: int
) -> tuple[pd.DataFrame, str | None]:
    rng = np.random.default_rng(seed)
    if preset == "blobs":
        X, y = skds.make_blobs(
            n_samples=n_samples, n_features=n_features, centers=n_classes,
            cluster_std=noise, random_state=seed,
        )
        df = pd.DataFrame(X, columns=[f"x{i + 1}" for i in range(n_features)])
        df["cluster"] = [f"簇{c}" for c in y]
        return df, "cluster"
    if preset == "moons":
        X, y = skds.make_moons(n_samples=n_samples, noise=noise * 0.4, random_state=seed)
        df = pd.DataFrame(X, columns=["x", "y"])
        df["label"] = np.where(y == 1, "上弦月", "下弦月")
        return df, "label"
    if preset == "circles":
        X, y = skds.make_circles(n_samples=n_samples, noise=noise * 0.2, factor=0.45, random_state=seed)
        df = pd.DataFrame(X, columns=["x", "y"])
        df["label"] = np.where(y == 1, "外圈", "内圈")
        return df, "label"
    if preset == "imbalanced":
        weights = [0.95, 0.05]
        X, y = skds.make_classification(
            n_samples=n_samples, n_features=max(n_features, 2), n_informative=2,
            n_redundant=0, n_classes=2, weights=weights, flip_y=min(noise * 0.05, 0.2),
            random_state=seed,
        )
        df = pd.DataFrame(X, columns=[f"f{i + 1}" for i in range(X.shape[1])])
        df["label"] = np.where(y == 1, "少数类", "多数类")
        return df, "label"
    if preset == "leaky":
        X, y = skds.make_classification(
            n_samples=n_samples, n_features=max(n_features, 2), n_informative=3,
            n_redundant=0, n_classes=2, flip_y=0.02, random_state=seed,
        )
        df = pd.DataFrame(X, columns=[f"f{i + 1}" for i in range(X.shape[1])])
        df["样本编号"] = np.arange(len(df)) + 1
        df["record_id_proxy"] = y * 100 + rng.normal(0, 1, len(df)).round(2)
        df["label"] = np.where(y == 1, "A", "B")
        return df, "label"
    if preset == "regression_linear":
        X, y = skds.make_regression(
            n_samples=n_samples, n_features=max(n_features, 2), n_informative=max(n_features, 2),
            noise=noise * 20, random_state=seed,
        )
        df = pd.DataFrame(X, columns=[f"f{i + 1}" for i in range(X.shape[1])])
        df["target"] = y.round(3)
        return df, "target"
    if preset == "regression_nonlinear":
        x1 = rng.uniform(-3, 3, n_samples)
        x2 = rng.uniform(-3, 3, n_samples)
        y = 2 * np.sin(x1) + 0.8 * x2 ** 2 + rng.normal(0, noise, n_samples)
        df = pd.DataFrame({"x1": x1.round(4), "x2": x2.round(4), "target": y.round(4)})
        return df, "target"
    if preset == "clusters":
        X, y = skds.make_blobs(
            n_samples=n_samples, n_features=max(n_features, 2), centers=n_classes,
            cluster_std=noise, random_state=seed,
        )
        df = pd.DataFrame(X, columns=[f"x{i + 1}" for i in range(X.shape[1])])
        return df, None
    raise DataError(f"未知的合成数据预设：{preset}")


def synthetic_preset_meta(key: str) -> dict[str, Any]:
    for p in SYNTHETIC_PRESETS:
        if p["key"] == key:
            return p
    raise DataError(f"未知的合成数据预设：{key}")


def decode_upload(content_base64: str) -> bytes:
    if "," in content_base64[:100]:
        content_base64 = content_base64.split(",", 1)[1]
    try:
        return base64.b64decode(content_base64, validate=False)
    except Exception as exc:  # noqa: BLE001
        raise DataError("文件内容解码失败。") from exc


def safe_name(name: str) -> str:
    name = re.sub(r"[\\/:*?\"<>|]+", "_", name).strip()
    return name[:60] or "未命名数据"


def dataset_path(dataset_id: str) -> Path:
    return datasets_dir() / f"{dataset_id}.csv"
