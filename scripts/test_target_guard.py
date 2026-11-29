"""目标列与任务类型不匹配时，必须给出可读的 400，而不是 IndexError。"""
from __future__ import annotations

import sys

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
c = httpx.Client(base_url=BASE, timeout=120, headers={"Connection": "close"})


def run(ds_id, algo, target):
    r = c.post("/api/experiments", json={
        "dataset_id": ds_id, "algorithm_id": algo, "target": target, "features": None,
        "params": {}, "preprocessing": {"missing": "median", "scaling": "standard",
                                        "test_size": 0.25, "cv": 5, "seed": 42},
    })
    return r


diabetes = c.post("/api/datasets/sample", json={"key": "diabetes"}).json()
for algo in ("logistic", "decision_tree", "random_forest"):
    r = run(diabetes["id"], algo, "disease_progression")
    print(algo, r.status_code, r.json().get("detail", "")[:80])
    assert r.status_code == 400, r.text[:300]
    assert "连续数值" in r.json()["detail"] and "回归" in r.json()["detail"]

r = run(diabetes["id"], "linear", "disease_progression")
print("linear", r.status_code, r.json().get("metrics", {}).get("primary", {}).get("value"))
assert r.status_code == 200, r.text[:300]

iris = c.post("/api/datasets/sample", json={"key": "iris"}).json()
r = run(iris["id"], "logistic", "species")
print("iris logistic", r.status_code)
assert r.status_code == 200, r.text[:300]

r = run(iris["id"], "linear", "species")
print("iris linear", r.status_code, r.json().get("detail", "")[:60])
assert r.status_code == 400 and "类别型" in r.json()["detail"]

print("TARGET GUARD PASS")
