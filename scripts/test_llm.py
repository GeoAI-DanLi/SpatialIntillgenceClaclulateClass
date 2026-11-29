"""验证大模型配置链路：设置 → 测试连接 → 对话 → 流式对话 → 脱敏。

前置：python scripts/mock_llm.py（监听 8020）
用法：python scripts/test_llm.py
"""
from __future__ import annotations

import json

import httpx

BASE = "http://127.0.0.1:8000"
MOCK = "http://127.0.0.1:8020/v1"

c = httpx.Client(base_url=BASE, timeout=60, headers={"Connection": "close"})

print("1) 初始设置")
print(c.get("/api/settings/llm").json())

print("2) 保存指向 mock 的配置")
saved = c.put("/api/settings/llm", json={
    "enabled": True,
    "base_url": MOCK,
    "model": "mock-model",
    "api_key": "sk-test-1234567890",
    "temperature": 0.2,
    "max_tokens": 256,
}).json()
print(saved)
assert saved["has_key"] and "1234567890" not in json.dumps(saved), "key 泄漏或未保存"

print("3) 测试连接")
test = c.post("/api/settings/llm/test").json()
print(test)
assert test["ok"], test

print("4) 非流式对话（带最近一次实验）")
runs = c.get("/api/experiments").json()["items"]
run_id = runs[0]["id"] if runs else None
chat = c.post("/api/agent/chat", json={"message": "这次实验为什么过拟合？", "run_id": run_id}).json()
print(chat["mode"], chat["answer"][:120])
assert chat["mode"] == "llm", chat

print("5) 流式对话")
with c.stream("POST", "/api/agent/stream", json={"message": "解释一下 gamma", "run_id": run_id}) as resp:
    assert resp.status_code == 200, resp.status_code
    events = []
    for line in resp.iter_lines():
        if line.startswith("data: "):
            events.append(json.loads(line[6:]))
text = "".join(e.get("text", "") for e in events if e["type"] == "delta")
meta = next((e for e in events if e["type"] == "meta"), {})
print("meta", meta.get("mode"), meta.get("model"))
print("text", text[:120])
assert meta.get("mode") == "llm" and text, events
assert events[-1]["type"] == "done"

print("6) 清除 Key，回到离线模式")
print(c.put("/api/settings/llm", json={"clear_key": True, "base_url": "https://api.deepseek.com/v1",
                                      "model": "deepseek-chat"}).json())
off = c.post("/api/agent/chat", json={"message": "过拟合是什么"}).json()
print(off["mode"], off["answer"][:60])
assert off["mode"] == "offline"

print("LLM CONFIG TEST PASS")
