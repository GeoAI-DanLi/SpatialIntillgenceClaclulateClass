"""ACO 页面验收：导航、运行、路线、收敛、回放。"""
from __future__ import annotations

import base64
import json
import time
import urllib.parse

import httpx
import websocket

CHROME = "http://127.0.0.1:9222"
BASE = "http://127.0.0.1:8000"
OUT = "D:/QQZone/MLPackage/.shots"
target = httpx.put(f"{CHROME}/json/new?{urllib.parse.quote(BASE + '/#/optimize', safe='')}").json()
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


def wait(expr, timeout=20):
    start = time.time()
    while time.time() - start < timeout:
        if ev(expr):
            return True
        time.sleep(0.3)
    return False


def click_text(text, selector="button"):
    js = (
        "(() => { const b=[...document.querySelectorAll('" + selector + "')]"
        ".find(x=>x.textContent.includes(" + json.dumps(text) + "));"
        " if(!b) return 'no'; b.click(); return 'ok'; })()"
    )
    return ev(js)


def shot(name):
    data = call("Page.captureScreenshot", {"format": "png"})["result"]["data"]
    with open(f"{OUT}/{name}.png", "wb") as f:
        f.write(base64.b64decode(data))
    print("  shot", name)


call("Page.enable")
call("Runtime.enable")
call("Emulation.setDeviceMetricsOverride",
     {"width": 1440, "height": 1000, "deviceScaleFactor": 1, "mobile": False})
time.sleep(2)

print("nav", ev("[...document.querySelectorAll('.nav button')].map(x=>x.textContent.trim())"))
print("title", ev("document.querySelector('.page-title')?.innerText"))
shot("aco_initial")

print("run", click_text("开始搜索"))
ok = wait("!!document.querySelector('.route-svg')", 30)
print("result", ok, "stats", ev("document.querySelector('.aco-stats')?.innerText.replace(/\\n/g,' | ')"))
time.sleep(0.6)
shot("aco_result")

print("replay", click_text("从头回放"))
time.sleep(0.9)
print("frame label", ev("document.querySelector('.card .section-sub')?.innerText"))
shot("aco_replay")

ev("document.querySelector('.conv-svg')?.scrollIntoView({block:'center'})")
time.sleep(0.6)
shot("aco_convergence")

print("console errors", ev("window.__errors || 'none'"))
ws.close()
httpx.get(f"{CHROME}/json/close/{target['id']}")
print("DONE")
