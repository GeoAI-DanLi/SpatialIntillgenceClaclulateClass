"""验证：糖尿病数据切到分类时给出提示并禁用训练，可一键改用回归。"""
from __future__ import annotations

import base64
import json
import time
import urllib.parse

import httpx
import websocket

CHROME = "http://127.0.0.1:9222"
BASE = "http://127.0.0.1:8000"
target = httpx.put(f"{CHROME}/json/new?{urllib.parse.quote(BASE + '/#/workbench', safe='')}").json()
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


def wait(expr, timeout=15):
    start = time.time()
    while time.time() - start < timeout:
        if ev(expr):
            return True
        time.sleep(0.3)
    return False


def click(expr):
    return ev(f"(() => {{ const b={expr}; if(!b) return 'no'; b.click(); return 'ok'; }})()")


def shot(name):
    data = call("Page.captureScreenshot", {"format": "png"})["result"]["data"]
    with open(f"D:/QQZone/MLPackage/.shots/{name}.png", "wb") as f:
        f.write(base64.b64decode(data))


call("Page.enable")
call("Runtime.enable")
call("Emulation.setDeviceMetricsOverride",
     {"width": 1440, "height": 1100, "deviceScaleFactor": 1, "mobile": False})
time.sleep(2)

print("sample", click("[...document.querySelectorAll('.source-card')].find(x=>x.textContent.includes('糖尿病进展'))"))
wait("!!document.querySelector('.dataset-card')")
time.sleep(0.8)
print("next", click("[...document.querySelectorAll('button')].find(x=>x.textContent.includes('下一步'))"))
wait("!!document.querySelector('.algo-grid') || !!document.querySelector('.seg button')")
time.sleep(0.8)
print("classification tab", click("[...document.querySelectorAll('.seg button')].find(x=>x.textContent.trim()==='分类')"))
time.sleep(0.6)
print("notice", ev("document.querySelector('.notice')?.innerText || ''")[:160])
print("disabled", ev("document.querySelector('.btn-primary.btn-lg')?.disabled"))
shot("target_warn")
print("fix", click("[...document.querySelectorAll('.notice button')].find(x=>x.textContent.includes('改用回归'))"))
time.sleep(1.2)
print("algo", ev("document.querySelector('.param-title, .param-head h3, .side-title')?.innerText || document.body.innerText.match(/回归/)?.[0] || ''"))
print("disabled after", ev("document.querySelector('.btn-primary.btn-lg')?.disabled"))
shot("target_fixed")

ws.close()
httpx.get(f"{CHROME}/json/close/{target['id']}")
print("DONE")
