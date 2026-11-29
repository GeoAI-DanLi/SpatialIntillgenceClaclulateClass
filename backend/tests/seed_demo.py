"""生成演示数据模板：每个新会话第一次打开时，会复制这 4 条示例记录。

用法（在 backend 目录）：python tests/seed_demo.py
会清空 data/ 后重建模板。
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import DATA_DIR, TEMPLATE_DIR  # noqa: E402

SID = "s" + "0" * 16

# 只清理演示会重建的目录；保留 data/settings.json、data/external 等用户资产。
settings_backup = None
settings_path = DATA_DIR / "settings.json"
if settings_path.exists():
    settings_backup = settings_path.read_bytes()
for name in ("sessions", "demo_template", "shares"):
    target = DATA_DIR / name
    if target.exists():
        shutil.rmtree(target)
DATA_DIR.mkdir(parents=True, exist_ok=True)
if settings_backup is not None:
    settings_path.write_bytes(settings_backup)

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)
client.cookies.set("mlsid", SID)


def dataset(kind: str, payload: dict) -> dict:
    r = client.post(f"/api/datasets/{kind}", json=payload)
    r.raise_for_status()
    return r.json()


def run(ds: dict, algo: str, target: str | None, params: dict, features: list[str] | None = None) -> dict:
    body = {
        "dataset_id": ds["id"],
        "algorithm_id": algo,
        "target": target,
        "features": features,
        "params": params,
        "preprocessing": {"missing": "median", "scaling": "standard",
                          "test_size": 0.25, "cv": 5, "seed": 42},
    }
    r = client.post("/api/experiments", json=body)
    r.raise_for_status()
    return r.json()


print("1/4 鸢尾花 + K 近邻")
iris = dataset("sample", {"key": "iris"})
res = run(iris, "knn", "species", {"n_neighbors": 5})
print("   ", res["metrics"]["details"]["accuracy"], res["explanation"]["headline"])

print("2/4 双月牙 + 无限深决策树（过拟合示例）")
moons = dataset("synthetic", {"preset": "moons", "n_samples": 120, "n_features": 2,
                              "n_classes": 2, "noise": 1.2, "seed": 5})
res = run(moons, "decision_tree", "label", {"max_depth": None})
print("   ", res["metrics"]["details"]["accuracy"], [d["id"] for d in res["explanation"]["diagnostics"]])

print("3/4 糖尿病 + 线性回归")
dia = dataset("sample", {"key": "diabetes"})
res = run(dia, "linear", "disease_progression", {})
print("   ", res["metrics"]["details"]["r2"], res["explanation"]["headline"])

print("4/4 分团数据 + K-Means")
blobs = dataset("synthetic", {"preset": "clusters", "n_samples": 300, "n_features": 2,
                              "n_classes": 3, "noise": 0.7, "seed": 7})
res = run(blobs, "kmeans", None, {"n_clusters": 3})
print("   ", res["metrics"]["details"]["silhouette"], res["explanation"]["headline"])

session_dir = DATA_DIR / "sessions" / SID
if not (session_dir / "app.db").exists():
    raise SystemExit("演示数据没有写入固定会话，请检查 Cookie 是否生效。")

if TEMPLATE_DIR.exists():
    shutil.rmtree(TEMPLATE_DIR)
shutil.copytree(session_dir, TEMPLATE_DIR)
shutil.rmtree(session_dir)

print("完成：演示模板已生成，新会话首次访问会自动复制这 4 条记录。")
