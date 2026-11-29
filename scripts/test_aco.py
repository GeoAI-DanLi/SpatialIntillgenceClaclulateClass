"""蚁群算法 API 冒烟：可复现、路线合法、参数校验。"""
from __future__ import annotations

import sys

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
c = httpx.Client(base_url=BASE, timeout=120, headers={"Connection": "close"})

payload = {"n_cities": 20, "ants": 18, "iterations": 40, "alpha": 1.0, "beta": 3.0,
           "rho": 0.1, "seed": 7, "layout": "random"}
r = c.post("/api/aco/solve", json=payload)
print("status", r.status_code)
assert r.status_code == 200, r.text[:300]
res = r.json()
print("best", res["best_length"], "nn", res["baseline_length"], "improve", res["improvement"], "ms", res["runtime_ms"])
assert len(res["best_tour"]) == 20
assert sorted(res["best_tour"]) == list(range(20))
assert len(res["best_tours"]) == 40
assert len(res["history"]) == 40
assert all(res["history"][i]["best"] >= res["history"][i + 1]["best"] - 1e-9 for i in range(39))
assert len(res["pheromone"]) == 20 and len(res["pheromone"][0]) == 20
assert res["best_length"] > 0 and res["runtime_ms"] >= 0

r2 = c.post("/api/aco/solve", json=payload)
assert r2.json()["best_length"] == res["best_length"]
print("deterministic ok")

bad = c.post("/api/aco/solve", json={**payload, "n_cities": 2})
print("bad", bad.status_code, bad.json().get("detail", "")[:40])
assert bad.status_code in (400, 422)

for layout in ("circle", "clusters"):
    rr = c.post("/api/aco/solve", json={**payload, "layout": layout})
    print(layout, rr.status_code, rr.json().get("best_length"))
    assert rr.status_code == 200

berlin = c.post("/api/aco/solve", json={**payload, "source": "berlin52", "iterations": 60})
print("berlin52", berlin.status_code, berlin.json().get("best_length"),
      "opt", berlin.json().get("optimal_length"), "gap", berlin.json().get("optimal_gap"))
assert berlin.status_code == 200
b = berlin.json()
assert len(b["cities"]) == 52 and b["optimal_length"] == 7542.0
assert b["optimal_gap"] is not None

custom_cities = [
    {"name": "A", "x": 0, "y": 0}, {"name": "B", "x": 1, "y": 0},
    {"name": "C", "x": 1, "y": 1}, {"name": "D", "x": 0, "y": 1},
    {"name": "E", "x": 0.5, "y": 0.5}, {"name": "F", "x": 2, "y": 2},
]
custom = c.post("/api/aco/solve", json={**payload, "source": "custom", "cities": custom_cities})
print("custom", custom.status_code, custom.json().get("dataset_name"), custom.json().get("best_length"))
assert custom.status_code == 200
assert custom.json()["dataset_name"] == "自定义坐标"
assert len(custom.json()["best_tour"]) == 6

print("ACO TEST PASS")
