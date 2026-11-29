import sys

import httpx

base = "http://127.0.0.1:8010"
print("health", httpx.get(base + "/api/health", timeout=5).json())
c = httpx.Client(base_url=base)
ds = c.post("/api/datasets/sample", json={"key": "iris"}).json()
r = c.post(
    "/api/experiments",
    json={
        "dataset_id": ds["id"],
        "algorithm_id": "knn",
        "target": "species",
        "features": None,
        "params": {},
        "preprocessing": {"missing": "median", "scaling": "standard", "test_size": 0.25, "cv": 5, "seed": 42},
    },
)
print("run", r.status_code, r.json()["metrics"]["primary"])
run_id = r.json()["id"]
print("html", c.get(f"/api/experiments/{run_id}/report").status_code)
print("docx", c.get(f"/api/experiments/{run_id}/report?format=docx").status_code)
print("runs", len(c.get("/api/experiments").json()["items"]))
print("chat", c.post("/api/agent/chat", json={"message": "过拟合是什么"}).json()["mode"])
print("page", httpx.get(base + "/", timeout=5).status_code)
