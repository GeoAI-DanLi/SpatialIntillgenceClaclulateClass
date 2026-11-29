"""验证 BP 神经网络分类/回归、代码生成、知识卡与预测。"""
from __future__ import annotations

import sys

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
c = httpx.Client(base_url=BASE, timeout=180, headers={"Connection": "close"})
print("algorithms", len(c.get("/api/algorithms").json()["items"]))
print("cards", len(c.get("/api/knowledge").json()["items"]))

iris = c.post("/api/datasets/sample", json={"key": "iris"}).json()
body = {
    "dataset_id": iris["id"], "algorithm_id": "mlp", "target": "species", "features": None,
    "params": {"hidden_layer_sizes": "128,64", "max_iter": 200},
    "preprocessing": {"missing": "median", "scaling": "standard", "test_size": 0.25, "cv": 5, "seed": 42},
}
r = c.post("/api/experiments", json=body)
print("mlp", r.status_code)
assert r.status_code == 200, r.text[:400]
res = r.json()
print("  acc", res["metrics"]["primary"]["value"], "layers", res["model"].get("hidden_layers"), "iter", res["model"].get("n_iter"))
assert res["model"]["hidden_layers"] == [128, 64]
code = c.get(f"/api/experiments/{res['id']}/code").json()["code"]
print("  code", [line for line in code.splitlines() if "MLPClassifier" in line][0])
assert "hidden_layer_sizes=(128, 64)" in code

schema = c.get(f"/api/experiments/{res['id']}/predict-schema").json()
row = {f["name"]: 5.1 for f in schema["features"] if f["kind"] == "numeric"}
pred = c.post(f"/api/experiments/{res['id']}/predict", json={"rows": [row]}).json()
print("  predict", pred["predictions"][0]["prediction"], pred["predictions"][0].get("probability"))

diabetes = c.post("/api/datasets/sample", json={"key": "diabetes"}).json()
body.update({"dataset_id": diabetes["id"], "algorithm_id": "mlp_reg", "target": "disease_progression",
             "params": {"hidden_layer_sizes": "64", "max_iter": 300}})
r = c.post("/api/experiments", json=body)
print("mlp_reg", r.status_code)
assert r.status_code == 200, r.text[:400]
res2 = r.json()
print("  r2", res2["metrics"]["primary"]["value"], "layers", res2["model"].get("hidden_layers"))
code2 = c.get(f"/api/experiments/{res2['id']}/code").json()["code"]
assert "MLPRegressor" in code2 and "hidden_layer_sizes=(64,)" in code2

body.update({"dataset_id": diabetes["id"], "algorithm_id": "mlp", "target": "disease_progression", "params": {}})
r = c.post("/api/experiments", json=body)
print("guard", r.status_code, r.json().get("detail", "")[:40])
assert r.status_code == 400

print("MLP TEST PASS")
