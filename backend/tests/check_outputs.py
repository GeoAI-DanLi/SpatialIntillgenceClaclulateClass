"""输出覆盖率检查：逐个算法跑一遍，打印图表/表格/模型信息，并校验关键产物。

用法：cd backend && python tests/check_outputs.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import data, runner, storage  # noqa: E402
from app.registry import get_algorithm  # noqa: E402
from app.schemas import PreprocessConfig  # noqa: E402

cfg = PreprocessConfig()
failures: list[str] = []


def make(df, name: str) -> dict:
    meta = data.save_dataset(df, name, "check")
    storage.save_dataset_meta(meta)
    return meta


def run(ds: dict, algo: str, target: str | None, params: dict | None = None) -> dict | None:
    t = time.time()
    try:
        r = runner.run_experiment(ds["id"], algo, target, None, params or {}, cfg)
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        failures.append(f"{algo}: {exc}")
        return None
    ms = int((time.time() - t) * 1000)
    charts = r["charts"]
    tables = r["tables"]["items"]
    sections = sorted({c.get("section", "?") for c in charts})
    print(f"  {algo:15s} {ms:5d}ms  charts={len(charts):2d} tables={len(tables):2d}  {sections}")
    return r


def need(r: dict | None, algo: str, chart_ids: list[str], table_ids: list[str]) -> None:
    if not r:
        return
    have_c = {c["id"].split("_")[0] for c in r["charts"]} | {c["id"] for c in r["charts"]}
    have_t = {t["id"] for t in r["tables"]["items"]}
    for cid in chart_ids:
        if cid not in have_c:
            failures.append(f"{algo}: 缺少图表 {cid}")
    for tid in table_ids:
        if tid not in have_t:
            failures.append(f"{algo}: 缺少表格 {tid}")


print("== 分类 ==")
iris = make(data.load_sample("iris"), "iris")
for algo, params in [
    ("knn", {}),
    ("logistic", {}),
    ("decision_tree", {"max_depth": None}),
    ("random_forest", {"n_estimators": 40}),
    ("svm", {}),
    ("naive_bayes", {}),
]:
    r = run(iris, algo, "species", params)
    spec = get_algorithm(algo)
    charts = ["confusion", "roc", "pr", "learning_curve", "boundary", "pdp"]
    if spec.importance != "none":
        charts.append("importance")
    tables = ["per_class", "predictions", "cv_folds"]
    if spec.importance != "none":
        tables.append("importance")
    need(r, algo, charts, tables)
    if algo == "decision_tree":
        need(r, algo, ["tree_structure"], ["tree_rules"])
    if algo == "svm":
        need(r, algo, [], ["support_vectors"])
    if algo == "logistic":
        need(r, algo, [], ["coefficients"])

print("== 二分类概率诊断 ==")
bc = make(data.load_sample("breast_cancer"), "breast")
r = run(bc, "logistic", "diagnosis")
need(r, "logistic-binary", ["calibration", "lift", "threshold", "proba_hist"], ["predictions"])

print("== 回归 ==")
dia = make(data.load_sample("diabetes"), "diabetes")
for algo, params in [("linear", {}), ("ridge", {}), ("lasso", {}),
                     ("tree_reg", {"max_depth": 5}), ("forest_reg", {"n_estimators": 40})]:
    r = run(dia, algo, "disease_progression", params)
    need(r, algo, ["pred_vs_true", "residual_hist", "residual_scatter", "qq", "pdp"],
         ["predictions", "cv_folds"])
    if algo in ("linear", "ridge", "lasso"):
        need(r, algo, [], ["coefficients"])

print("== 聚类 ==")
blobs, _ = data.make_synthetic("clusters", 240, 2, 3, 0.7, 7)
b = make(blobs, "blobs")
r = run(b, "kmeans", None, {"n_clusters": 3})
need(r, "kmeans", ["cluster_scatter", "elbow", "silhouette_samples"], ["cluster_profile"])

r = run(b, "agglomerative", None, {"n_clusters": 3})
need(r, "agglomerative", ["cluster_scatter", "dendrogram", "silhouette_samples"], ["cluster_profile"])

r = run(b, "dbscan", None, {"eps": 0.5, "min_samples": 5})
need(r, "dbscan", ["cluster_scatter", "kdistance", "silhouette_samples"], ["cluster_profile"])

print("== 降维 ==")
r = run(b, "pca", None, {"n_components": 2})
need(r, "pca", ["projection", "pca_variance", "pca_cumulative", "pca_loadings"], ["pca_loadings_table"])

r = run(b, "tsne", None, {"perplexity": 20, "max_iter": 500})
need(r, "tsne", ["projection"], [])

print("== 模型信息 ==")
if r:
    print("  model:", r["model"])

print()
if failures:
    print("FAILURES:")
    for f in failures:
        print("  -", f)
    sys.exit(1)
print("ALL OUTPUT CHECKS PASS")
