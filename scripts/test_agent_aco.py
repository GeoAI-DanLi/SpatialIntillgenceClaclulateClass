"""验证 ACO 上下文问答：离线也要引用本次搜索数字与知识卡。"""
from __future__ import annotations

import sys

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
c = httpx.Client(base_url=BASE, timeout=60, headers={"Connection": "close"})
c.put("/api/settings/llm", json={"clear_key": True})

ctx = {
    "n_cities": 52, "ants": 18, "iterations": 40,
    "alpha": 1.0, "beta": 3.0, "rho": 0.1, "seed": 7, "layout": "berlin52",
    "source": "berlin52", "dataset_name": "TSPLIB · Berlin 52",
    "optimal_length": 7542.0, "optimal_gap": 3.2,
    "best_length": 7784.3, "baseline_length": 8980.9, "improvement": 13.3,
    "runtime_ms": 280, "frame": 40, "current_best": 7784.3,
    "tour": list(range(52)),
}
r = c.post("/api/agent/chat", json={
    "message": "这次蚁群搜索的结果说明什么？alpha 调大会怎样？",
    "run_id": None,
    "history": [],
    "aco_context": ctx,
}).json()
print("mode", r["mode"], "sources", [s["id"] for s in r["sources"]])
print(r["answer"][:200].replace("\n", " "))
assert "aco" in [s["id"] for s in r["sources"]]
assert "7784.3" in r["answer"]
assert "8980.9" in r["answer"]
assert "13.3" in r["answer"]
assert "7542" in r["answer"]

with c.stream("POST", "/api/agent/stream", json={
    "message": "蚁群算法的 alpha 和 beta 分别控制什么？",
    "aco_context": ctx,
}) as resp:
    events = []
    for line in resp.iter_lines():
        if line.startswith("data: "):
            events.append(__import__("json").loads(line[6:]))
meta = next(e for e in events if e["type"] == "meta")
print("stream", meta["mode"], [s["id"] for s in meta["sources"]])
assert meta["sources"]

print("ACO AGENT TEST PASS")
