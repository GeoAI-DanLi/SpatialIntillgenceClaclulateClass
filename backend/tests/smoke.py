"""端到端冒烟测试：直接调用 API 层，覆盖数据、训练、解释、导出。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)
failures: list[str] = []


def check(name: str, cond: bool, extra: str = "") -> None:
    if cond:
        print(f"  PASS  {name} {extra}")
    else:
        print(f"  FAIL  {name} {extra}")
        failures.append(name)


def run(dataset_id: str, algo: str, target: str | None, params: dict | None = None,
        features: list[str] | None = None, test_size: float = 0.25) -> dict:
    body = {
        "dataset_id": dataset_id,
        "algorithm_id": algo,
        "target": target,
        "features": features,
        "params": params or {},
        "preprocessing": {"missing": "median", "scaling": "standard",
                          "test_size": test_size, "cv": 5, "seed": 42},
    }
    r = client.post("/api/experiments", json=body)
    if r.status_code != 200:
        print("    ERROR", r.status_code, r.text[:500])
        return {}
    return r.json()


print("== 算法注册表 ==")
r = client.get("/api/algorithms")
check("GET /api/algorithms", r.status_code == 200 and len(r.json()["items"]) == 18,
      f"count={len(r.json()['items']) if r.status_code == 200 else '?'}")

print("== 内置数据 ==")
r = client.post("/api/datasets/sample", json={"key": "iris"})
check("载入 iris", r.status_code == 200, "" if r.status_code == 200 else r.text[:300])
ds = r.json()
print("    profile:", ds["profile"]["n_rows"], "x", ds["profile"]["n_cols"],
      "target:", ds["suggested_target"], "task:", ds["suggested_task"])

print("== 分类算法 ==")
cls_algos = [
    ("knn", {}),
    ("logistic", {}),
    ("decision_tree", {"max_depth": None}),
    ("random_forest", {"max_depth": 6}),
    ("svm", {"kernel": "rbf"}),
    ("naive_bayes", {}),
]
for algo, params in cls_algos:
    t0 = time.time()
    res = run(ds["id"], algo, "species", params)
    dt = (time.time() - t0) * 1000
    if not res:
        failures.append(f"iris/{algo}")
        continue
    acc = res["metrics"]["details"].get("accuracy")
    n_charts = len(res["charts"])
    n_diags = len(res["explanation"]["diagnostics"])
    check(f"{algo} 训练", acc is not None and n_charts >= 3,
          f"acc={acc} charts={n_charts} diags={n_diags} {dt:.0f}ms")

print("== 回归算法 ==")
r = client.post("/api/datasets/sample", json={"key": "diabetes"})
dds = r.json()
for algo, params in [("linear", {}), ("ridge", {"alpha": 1.0}), ("tree_reg", {"max_depth": 4}),
                     ("forest_reg", {"n_estimators": 60})]:
    res = run(dds["id"], algo, "disease_progression", params)
    if not res:
        failures.append(f"diabetes/{algo}")
        continue
    m = res["metrics"]["details"]
    check(f"{algo} 训练", m.get("r2") is not None, f"r2={m.get('r2')} maе={m.get('mae')}")

print("== 聚类 ==")
r = client.post("/api/datasets/synthetic",
                json={"preset": "clusters", "n_samples": 240, "n_features": 2,
                      "n_classes": 3, "noise": 0.7, "seed": 7})
cds = r.json()
for algo, params in [("kmeans", {"n_clusters": 3}), ("agglomerative", {"n_clusters": 3}),
                     ("dbscan", {"eps": 0.5, "min_samples": 4})]:
    res = run(cds["id"], algo, None, params)
    if not res:
        failures.append(f"clusters/{algo}")
        continue
    sil = res["metrics"]["details"].get("silhouette")
    check(f"{algo} 聚类", len(res["charts"]) >= 1, f"silhouette={sil} charts={len(res['charts'])}")

print("== 降维 ==")
res = run(cds["id"], "pca", None, {"n_components": 2})
check("pca", bool(res) and res["metrics"]["details"].get("total_explained") is not None,
      f"explained={res.get('metrics', {}).get('details', {}).get('total_explained')}" if res else "")
res = run(cds["id"], "tsne", None, {"perplexity": 20, "max_iter": 500})
check("tsne", bool(res) and len(res["charts"]) >= 1, f"charts={len(res['charts']) if res else 0}")

print("== 解释质量抽查（双月牙 + 无限深树）==")
r = client.post("/api/datasets/synthetic",
                json={"preset": "moons", "n_samples": 200, "n_features": 2,
                      "n_classes": 2, "noise": 0.9, "seed": 3})
mds = r.json()
res = run(mds["id"], "decision_tree", "label", {"max_depth": None})
if res:
    diags = res["explanation"]["diagnostics"]
    ids = [d["id"] for d in diags]
    print("    headline:", res["explanation"]["headline"])
    print("    diags:", ids)
    print("    metrics:", {k: res["metrics"]["details"].get(k) for k in ("train_score", "accuracy")})
    check("过拟合诊断触发", any(d in ids for d in ("overfit_gap", "slight_overfit")), str(ids))
    check("解释含数字", any(ch.isdigit() for ch in res["explanation"]["summary"]), "")

print("== 导出 ==")
if res:
    run_id = res["id"]
    h = client.get(f"/api/experiments/{run_id}/report?format=html")
    check("HTML 报告", h.status_code == 200 and "<html" in h.text and "data:image/png;base64" in h.text,
          f"bytes={len(h.content)}")
    d = client.get(f"/api/experiments/{run_id}/report?format=docx")
    check("Word 报告", d.status_code == 200 and d.content[:2] == b"PK", f"bytes={len(d.content)}")

print("== 历史 ==")
h = client.get("/api/experiments")
check("历史列表", h.status_code == 200 and len(h.json()["items"]) >= 10,
      f"count={len(h.json()['items']) if h.status_code == 200 else '?'}")

print("== 错误处理 ==")
bad = client.post("/api/experiments", json={"dataset_id": "nope", "algorithm_id": "knn", "target": "x"})
check("不存在的数据集返回 400/404", bad.status_code in (400, 404), str(bad.status_code))

print()
if failures:
    print("FAILURES:", failures)
    sys.exit(1)
print("ALL PASS")
