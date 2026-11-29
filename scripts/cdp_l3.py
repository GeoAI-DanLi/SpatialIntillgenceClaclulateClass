"""L3 验收：选 KNN 实验，让助手改参并一键重跑。"""
from __future__ import annotations

import base64
import json
import time
import urllib.parse

import httpx
import websocket

CHROME = "http://127.0.0.1:9222"
BASE = "http://127.0.0.1:8000"
target = httpx.put(f"{CHROME}/json/new?{urllib.parse.quote(BASE + '/#/assistant', safe='')}").json()
ws = websocket.create_connection(target["webSocketDebuggerUrl"], timeout=60)
counter = 0


def call(method, params=None):
    global counter
    counter += 1
    ws.send(json.dumps({"id": counter, "method": method, "params": params or {}}))
    while True:
        msg = json.loads(ws.recv())
        if msg.get("id") == counter:
            return msg


def ev(expr):
    res = call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
    return res.get("result", {}).get("result", {}).get("value")


def wait(expr, timeout=25):
    start = time.time()
    while time.time() - start < timeout:
        if ev(expr):
            return True
        time.sleep(0.3)
    return False


call("Page.enable")
call("Runtime.enable")
call("Emulation.setDeviceMetricsOverride",
     {"width": 1440, "height": 1100, "deviceScaleFactor": 1, "mobile": False})
time.sleep(2)

runs = ev("fetch('/api/experiments').then(r=>r.json()).then(d=>d.items)")
knn = next((r for r in runs if r["algorithm_id"] == "knn"), None)
print("knn run", knn and knn["id"])
assert knn, "no knn run"

ev("(()=>{const b=[...document.querySelectorAll('button')].find(x=>x.textContent.includes('清空对话')); if(b) b.click();})()")
time.sleep(0.6)
print("messages after clear", ev("document.querySelectorAll('.msg').length"))

ev(
    "(() => { const s=document.querySelector('.run-select');"
    " const setter=Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype,'value').set;"
    f" setter.call(s,{json.dumps(knn['id'])}); s.dispatchEvent(new Event('change',{{bubbles:true}}));"
    " return s.value; })()"
)
time.sleep(0.5)
ev(
    "(() => { const i=document.querySelector('.chat-input input');"
    " const setter=Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype,'value').set;"
    " setter.call(i,'把 n_neighbors 改成 15 重跑');"
    " i.dispatchEvent(new Event('input',{bubbles:true})); return i.value; })()"
)
time.sleep(0.3)
ev("document.querySelector('.chat-input button').click()")
print("action card", wait("!!document.querySelector('.agent-action')", 25))
print("params", ev("document.querySelector('.agent-action')?.innerText || ''"))
ev("document.querySelector('.agent-action button').click()")
done = wait("document.body.innerText.includes('已重跑')", 40)
print("rerun done", done)
print("summary", ev("document.querySelector('.agent-action')?.innerText || ''")[:200])
data = call("Page.captureScreenshot", {"format": "png"})["result"]["data"]
with open("D:/QQZone/MLPackage/.shots/p1_l3_knn.png", "wb") as f:
    f.write(base64.b64decode(data))

ws.close()
httpx.get(f"{CHROME}/json/close/{target['id']}")
print("L3 DONE")
