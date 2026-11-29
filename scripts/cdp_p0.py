"""P0/P1 页面验收：先猜后验、对照实验、练习、分享、L3 改参重跑。"""
from __future__ import annotations

import base64
import json
import time
import urllib.parse

import httpx
import websocket

CHROME = "http://127.0.0.1:9222"
BASE = "http://127.0.0.1:8000"


def new_target(url: str) -> dict:
    return httpx.put(f"{CHROME}/json/new?{urllib.parse.quote(url, safe='')}").json()


target = new_target(f"{BASE}/#/workbench")
ws = websocket.create_connection(target["webSocketDebuggerUrl"], timeout=60)
counter = 0


def call(method: str, params: dict | None = None) -> dict:
    global counter
    counter += 1
    ws.send(json.dumps({"id": counter, "method": method, "params": params or {}}))
    while True:
        msg = json.loads(ws.recv())
        if msg.get("id") == counter:
            return msg


def ev(expr: str):
    res = call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
    return res.get("result", {}).get("result", {}).get("value")


def wait(expr: str, timeout: float = 15) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        if ev(expr):
            return True
        time.sleep(0.3)
    return False


def click_text(text: str) -> str:
    js = (
        "(() => { const b=[...document.querySelectorAll('button,a')]"
        f".find(x=>x.textContent.trim().includes({json.dumps(text)}));"
        " if(!b) return 'no'; b.click(); return 'ok'; })()"
    )
    return ev(js)


def shot(name: str) -> None:
    data = call("Page.captureScreenshot", {"format": "png"})["result"]["data"]
    with open(f"D:/QQZone/MLPackage/.shots/{name}.png", "wb") as f:
        f.write(base64.b64decode(data))
    print("  shot", name)


call("Page.enable")
call("Runtime.enable")
call("Emulation.setDeviceMetricsOverride",
     {"width": 1440, "height": 1100, "deviceScaleFactor": 1, "mobile": False})
time.sleep(2)

print("1) 工作台：先猜后验")
ev("location.hash='#/workbench'")
time.sleep(1.5)
print("  iris", click_text("鸢尾花"))
wait("!!document.querySelector('.source-grid')")
time.sleep(0.8)
print("  next", click_text("下一步"))
ok = wait("!!document.querySelector('.prediction-box')", 10)
print("  prediction box", ok)
shot("p0_predict")

print("2) 对照实验")
ev("location.hash='#/compare'")
time.sleep(2)
print("  compare", click_text("开始对比"))
ok = wait("!!document.querySelector('.compare-heads')", 20)
print("  compare loaded", ok)
time.sleep(0.8)
shot("p0_compare")

print("3) 练习")
ev("location.hash='#/practice'")
time.sleep(1.5)
print("  quiz", click_text("生成 3 道题"))
ok = wait("!!document.querySelector('.quiz-block')", 25)
print("  quiz loaded", ok)
time.sleep(0.6)
shot("p0_practice")

print("4) 历史 + 分享")
runs = ev("fetch('/api/experiments').then(r=>r.json()).then(d=>d.items.map(x=>x.id))")
run_id = runs[0]
ev(f"location.hash='#/history/{run_id}'")
ok = wait("!!document.querySelector('.result-head')", 15)
print("  detail", ok)
time.sleep(0.8)
print("  share", click_text("分享"))
ok = wait("!!document.querySelector('.modal input')", 10)
link = ev("document.querySelector('.modal input')?.value || ''")
print("  link", link[:80])
shot("p0_share_modal")
if link:
    ev(f"location.href={json.dumps(link)}")
    ok = wait("!!document.querySelector('.share-banner')", 15)
    print("  share page", ok)
    time.sleep(0.8)
    shot("p0_share_page")

print("5) 智能体 L3：改参重跑")
ev("location.hash='#/assistant'")
time.sleep(2)
# 选择第一次实验
ev(
    "(() => { const s=document.querySelector('.run-select');"
    " const setter=Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype,'value').set;"
    f" setter.call(s,{json.dumps(run_id)}); s.dispatchEvent(new Event('change',{{bubbles:true}}));"
    " return s.value; })()"
)
time.sleep(0.5)
ev(
    "(() => { const i=document.querySelector('.chat-input input');"
    " const setter=Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype,'value').set;"
    " setter.call(i,'把 n_neighbors 改成 15 重跑');"
    " i.dispatchEvent(new Event('input',{bubbles:true}));"
    " return i.value; })()"
)
time.sleep(0.3)
print("  send", click_text("发送"))
ok = wait("!!document.querySelector('.agent-action')", 20)
print("  action card", ok)
time.sleep(0.6)
shot("p0_agent_action")
if ok:
    print("  rerun", click_text("按建议重跑"))
    done = wait("document.body.innerText.includes('已重跑')", 30)
    print("  rerun done", done)
    time.sleep(0.8)
    shot("p0_agent_done")

ws.close()
httpx.get(f"{CHROME}/json/close/{target['id']}")
print("CDP P0 UI CHECK DONE")
