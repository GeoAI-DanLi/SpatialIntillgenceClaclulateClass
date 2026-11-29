"""验证检索、教学模式与引用来源。

前置：主服务 8000 + mock 8020（python scripts/mock_llm.py）
用法：python scripts/test_agent.py
"""
from __future__ import annotations

import httpx

BASE = "http://127.0.0.1:8000"
MOCK = "http://127.0.0.1:8020/v1"

c = httpx.Client(base_url=BASE, timeout=60, headers={"Connection": "close"})

print("1) 知识库规模")
items = c.get("/api/knowledge").json()["items"]
algo = [i for i in items if i["task"] != "concept"]
concept = [i for i in items if i["task"] == "concept"]
print(f"  算法卡 {len(algo)} 张，概念卡 {len(concept)} 张")
assert len(algo) == 18 and len(concept) >= 12

print("2) 离线检索")
cases = [
    ("gamma 调大以后边界为什么会变碎？", {"svm"}),
    ("偏差和方差怎么区分？", {"bias_variance"}),
    ("准确率和 F1 有什么区别", {"metrics"}),
    ("K-Means 的 k 怎么选", {"kmeans"}),
    ("数据泄漏是什么", {"leakage"}),
]
for q, expect in cases:
    r = c.post("/api/agent/chat", json={"message": q}).json()
    ids = {s["id"] for s in r["sources"]}
    print("  ", q[:18], "→", sorted(ids))
    assert ids & expect, (q, ids, expect)

print("3) 四种模式（mock）")
c.put("/api/settings/llm", json={"base_url": MOCK, "model": "mock-model", "api_key": "sk-agent-test"})
checks = [
    ("chat", "请解释过拟合", None, "普通"),
    ("lesson", "系统讲解决策树", None, "讲解"),
    ("quiz", "出几道题考我", None, "出题"),
    ("compare", "对比 KNN 和决策树", "decision_tree", "对比"),
]
for mode, msg, compare, expect_mode in checks:
    r = c.post("/api/agent/chat", json={
        "message": msg, "mode": mode, "compare_with": compare, "level": "beginner",
    }).json()
    print("  ", mode, "→", r["mode"], r["answer"][:60])
    assert r["mode"] == "llm" and f"模式={expect_mode}" in r["answer"], r

print("4) 流式 + 引用")
with c.stream("POST", "/api/agent/stream", json={"message": "讲讲 KNN 的 k", "mode": "lesson"}) as resp:
    events = []
    for line in resp.iter_lines():
        if line.startswith("data: "):
            events.append(__import__("json").loads(line[6:]))
meta = next(e for e in events if e["type"] == "meta")
print("   meta", meta["mode"], [s["id"] for s in meta["sources"]])
assert meta["sources"] and meta["mode"] == "llm"
assert any("模式=讲解" in e.get("text", "") for e in events if e["type"] == "delta")

print("5) 清理 Key")
print(c.put("/api/settings/llm", json={"clear_key": True}).json()["configured"])
print("AGENT TEST PASS")
