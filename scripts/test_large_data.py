"""大样本（加州房价量级，约 2 万行）回归冒烟：上限、耗时、输出大小。"""
from __future__ import annotations

import io
import json
import sys
import time

import httpx
import numpy as np
import pandas as pd

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
c = httpx.Client(base_url=BASE, timeout=300, headers={"Connection": "close"})

rng = np.random.default_rng(42)
n = 20_640
df = pd.DataFrame({
    "MedInc": rng.gamma(2.0, 1.5, n),
    "HouseAge": rng.integers(1, 53, n),
    "AveRooms": rng.normal(5.4, 2.0, n).clip(1, 20),
    "AveBedrms": rng.normal(1.1, 0.4, n).clip(0.5, 5),
    "Population": rng.integers(3, 3000, n),
    "AveOccup": rng.normal(3.0, 1.2, n).clip(1, 12),
    "Latitude": rng.uniform(32.5, 42.0, n),
    "Longitude": rng.uniform(-124.3, -114.1, n),
})
df["median_house_value"] = (
    0.45 * df["MedInc"] * 100_000 / 8 + 120_000
    + rng.normal(0, 35_000, n)
)
text = df.to_csv(index=False)
print("rows", len(df), "csv MB", round(len(text) / 1024 / 1024, 2))

t0 = time.time()
ds = c.post("/api/datasets/text", json={"name": "加州房价模拟", "text": text}).json()
print("upload", round(time.time() - t0, 2), "s", ds["profile"]["n_rows"], ds["suggested_target"])

body = {
    "dataset_id": ds["id"], "algorithm_id": "linear", "target": "median_house_value",
    "features": None, "params": {},
    "preprocessing": {"missing": "median", "scaling": "standard", "test_size": 0.25, "cv": 5, "seed": 42},
}
t0 = time.time()
r = c.post("/api/experiments", json=body)
print("linear", r.status_code, round(time.time() - t0, 1), "s", "json KB", round(len(r.content) / 1024, 1))
assert r.status_code == 200, r.text[:400]
res = r.json()
print("  R2", res["metrics"]["primary"]["value"], "charts", len(res["charts"]))
for ch in res["charts"]:
    if ch["id"] == "pred_vs_true":
        print("  pred_vs_true points", len(ch["data"]["series"][0]["points"]))

body["algorithm_id"] = "forest_reg"
body["params"] = {"n_estimators": 40, "max_depth": 14}
t0 = time.time()
r = c.post("/api/experiments", json=body)
print("forest40", r.status_code, round(time.time() - t0, 1), "s", "json KB", round(len(r.content) / 1024, 1))
assert r.status_code == 200, r.text[:400]

print("too_many")
big = pd.DataFrame({"x": rng.normal(size=50_001), "y": rng.normal(size=50_001)})
r = c.post("/api/datasets/text", json={"name": "too big", "text": big.to_csv(index=False)})
print(" ", r.status_code, r.json().get("detail", "")[:80])
assert r.status_code == 400 and "50000" in r.json()["detail"]

print("LARGE DATA PASS")
