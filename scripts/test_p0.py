"""P0/P1 后端能力验收：先猜后验、分享、重跑、对照、预测、代码、任务单、测验。"""
from __future__ import annotations

import httpx

BASE = "http://127.0.0.1:8000"
c = httpx.Client(base_url=BASE, timeout=90, headers={"Connection": "close"})

print("1) 数据集 + 带预测的训练")
ds = c.post("/api/datasets/sample", json={"key": "iris"}).json()
body = {
    "dataset_id": ds["id"], "algorithm_id": "knn", "target": "species",
    "features": None, "params": {"n_neighbors": 5},
    "preprocessing": {"missing": "median", "scaling": "standard", "test_size": 0.25, "cv": 5, "seed": 42},
    "prediction": {"bucket": "80-90", "overfit": "no", "confidence": 4, "note": "猜中等"},
}
r = c.post("/api/experiments", json=body)
print("   status", r.status_code)
assert r.status_code == 200, r.text[:400]
run = r.json()
print("   review", run["prediction_review"])
assert run["prediction_review"]["actual_bucket"]
assert run["predictions_full"]["index"]
assert run["has_model"]

print("2) 代码对照")
code = c.get(f"/api/experiments/{run['id']}/code").json()["code"]
print("   lines", len(code.splitlines()))
assert "KNeighborsClassifier" in code and "train_test_split" in code

print("3) 新样本预测（单条 + CSV）")
schema = c.get(f"/api/experiments/{run['id']}/predict-schema").json()
print("   features", [f["name"] for f in schema["features"]])
row = {f["name"]: (5.1 if f["kind"] == "numeric" else "setosa") for f in schema["features"]}
one = c.post(f"/api/experiments/{run['id']}/predict", json={"rows": [row]}).json()
print("   one", one["predictions"][0]["prediction"])
header = ",".join(f["name"] for f in schema["features"])
csv = header + "\n" + ",".join(str(row[f["name"]]) for f in schema["features"]) + "\n"
batch = c.post(f"/api/experiments/{run['id']}/predict", json={"csv_text": csv}).json()
print("   batch", len(batch["predictions"]))
assert one["predictions"] and batch["predictions"]

print("4) 任务单")
w = c.patch(f"/api/experiments/{run['id']}/worksheet", json={"text": "训练 0.98，测试 0.92；最常错的是 versicolor。"}).json()
print("   saved", w["ok"])
assert c.get(f"/api/experiments/{run['id']}").json()["worksheet"].startswith("训练")

print("5) 分享与公开只读")
share = c.post(f"/api/experiments/{run['id']}/share").json()
print("   token", share["token"])
pub = c.get(f"/api/public/shares/{share['token']}")
print("   public", pub.status_code, pub.json()["id"] == run["id"])
assert pub.status_code == 200
assert c.get(f"/api/public/shares/{share['token']}/report").status_code == 200

print("6) 一键重跑")
rerun = c.post(f"/api/experiments/{run['id']}/rerun", json={"overrides": {"n_neighbors": 15}}).json()
print("   new", rerun["id"], rerun["config"]["params"]["n_neighbors"])
assert rerun["config"]["params"]["n_neighbors"] == 15

print("7) 对照实验")
cmp = c.post("/api/experiments/compare", json={"ids": [run["id"], rerun["id"]]}).json()
print("   metrics", len(cmp["metrics"]), "errors", cmp["errors"]["supported"])
print("   changed", [p["key"] for p in cmp["params"] if p["changed"]])
assert cmp["errors"]["supported"]
assert any(p["key"] == "n_neighbors" and p["changed"] for p in cmp["params"])

print("8) 测验（离线兜底）")
quiz = c.post("/api/quiz", json={"algorithm_id": "knn", "n": 3}).json()
print("   mode", quiz["mode"], "questions", len(quiz["questions"]))
assert quiz["questions"]

print("P0/P1 BACKEND TEST PASS")
