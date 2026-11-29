"""用 CDP 驱动无头 Chrome，验证智能助手流式回答的渲染。

前置：
  1. 主服务 8000 已启动，并已配置可用的模型（或 mock 8020）；
  2. Chrome 以 --remote-debugging-port=9222 启动。

用法：python scripts/cdp_check.py
"""
from __future__ import annotations

import base64
import json
import time
import urllib.parse

import httpx
import websocket

URL = "http://127.0.0.1:8000/?settings=0#/assistant"
CHROME = "http://127.0.0.1:9222"

target = httpx.put(f"{CHROME}/json/new?{urllib.parse.quote(URL, safe='')}").json()
ws = websocket.create_connection(target["webSocketDebuggerUrl"], timeout=40)
counter = 0


def call(method: str, params: dict | None = None) -> dict:
    global counter
    counter += 1
    ws.send(json.dumps({"id": counter, "method": method, "params": params or {}}))
    while True:
        msg = json.loads(ws.recv())
        if msg.get("id") == counter:
            return msg


def evaluate(expr: str):
    res = call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
    return res.get("result", {}).get("result", {}).get("value")


call("Page.enable")
call("Runtime.enable")
call("Emulation.setDeviceMetricsOverride",
     {"width": 1280, "height": 1600, "deviceScaleFactor": 1, "mobile": False})
time.sleep(3)

print("title", evaluate("document.title"))
print("status", evaluate("document.querySelector('.assistant-toolbar .chip')?.innerText"))

clicked = evaluate(
    "(() => { const b=[...document.querySelectorAll('.assistant-modes button')]"
    ".find(x=>x.textContent.includes('系统讲解')); if(!b) return 'no-button'; b.click(); return 'clicked'; })()"
)
print("click", clicked)

text = ""
for i in range(60):
    time.sleep(0.5)
    text = evaluate(
        "(() => { const m=document.querySelectorAll('.msg:not(.me) .bubble');"
        "return m.length? m[m.length-1].innerText : ''; })()"
    ) or ""
    if "模拟回复" in text or len(text) > 60:
        break
print("reply:", text[:300])
sources = evaluate(
    "(() => [...document.querySelectorAll('.msg-sources button')].map(b=>b.textContent))()"
)
print("sources:", sources)
notice = evaluate("document.querySelector('.notice')?.innerText || ''")
print("notice:", notice[:300])
if len(text) < 5:
    print("body:", (evaluate("document.body.innerText") or "")[-800:])

metrics = call("Page.getLayoutMetrics")["result"]["contentSize"]
w, h = int(metrics["width"]), min(int(metrics["height"]), 6000)
shot = call("Page.captureScreenshot",
            {"format": "png", "captureBeyondViewport": True,
             "clip": {"x": 0, "y": 0, "width": w, "height": h, "scale": 1}})
with open("D:/QQZone/MLPackage/.shots/chat.png", "wb") as f:
    f.write(base64.b64decode(shot["result"]["data"]))
print("saved .shots/chat.png", w, h)

ws.close()
httpx.get(f"{CHROME}/json/close/{target['id']}")
