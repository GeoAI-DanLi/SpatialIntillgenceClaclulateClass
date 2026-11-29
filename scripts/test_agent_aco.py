"""验证 ACO 上下文问答：离线也要引用本次搜索数字与知识卡。"""
from __future__ import annotations

import sys

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
c = httpx.Client(base_url=BASE, timeout=60, headers={"Connection": "close"})
c.put("/api/settings/llm", json={"clear_key": True})

ctx = {
    "n_cities": 20, "ants": 18, "iterations": 40,
    "alpha": 1.0, "beta": 3.0, "rho": 0.1, "seed": 7, "layout": "random",
    "best_length": 3.45875, "baseline_length": 4.5088, "improvement": 23.29,
    "runtime_ms": 280, "frame": 40, "current_best": 3.45875,
    "tour": list(range(20)),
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
assert "3.45875" in r["answer"] or "3.4588" in r["answer"]
assert "4.5088" in r["answer"]
assert "23.29" in r["answer"]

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
