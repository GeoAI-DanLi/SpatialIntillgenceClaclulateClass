"""对打包版做一次 P0/P1 冒烟。用法：python scripts/test_portable_p0.py [base]"""
from __future__ import annotations

import sys

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8010"
c = httpx.Client(base_url=BASE, timeout=90, headers={"Connection": "close"})
print("health", c.get("/api/health").status_code)
print("cards", len(c.get("/api/knowledge").json()["items"]))
ds = c.post("/api/datasets/sample", json={"key": "iris"}).json()
r = c.post("/api/experiments", json={
    "dataset_id": ds["id"], "algorithm_id": "knn", "target": "species", "features": None,
    "params": {"n_neighbors": 5},
    "preprocessing": {"missing": "median", "scaling": "standard", "test_size": 0.25, "cv": 5, "seed": 42},
    "prediction": {"bucket": "80-90", "overfit": "no", "confidence": 4, "note": "x"},
}).json()
rid = r["id"]
print("run", rid, "review", r["prediction_review"]["actual_bucket"], "model", r["has_model"])
print("code lines", len(c.get(f"/api/experiments/{rid}/code").json()["code"].splitlines()))
schema = c.get(f"/api/experiments/{rid}/predict-schema").json()
row = {f["name"]: 5.1 for f in schema["features"] if f["kind"] == "numeric"}
print("predict", c.post(f"/api/experiments/{rid}/predict", json={"rows": [row]}).json()["predictions"][0]["prediction"])
sh = c.post(f"/api/experiments/{rid}/share").json()
print("share", c.get(f"/api/public/shares/{sh['token']}").status_code,
      c.get(f"/api/public/shares/{sh['token']}/report").status_code)
runs = [x["id"] for x in c.get("/api/experiments").json()["items"]]
cmp = c.post("/api/experiments/compare", json={"ids": runs[:2]}).json()
print("compare metrics", len(cmp["metrics"]), "errors", cmp["errors"]["supported"])
print("rerun", c.post(f"/api/experiments/{rid}/rerun", json={"overrides": {"n_neighbors": 15}}).status_code)
print("quiz", c.post("/api/quiz", json={"algorithm_id": "knn"}).json()["mode"])
print("PORTABLE P0 OK")
