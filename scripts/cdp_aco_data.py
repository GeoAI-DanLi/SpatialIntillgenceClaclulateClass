"""ACO 数据来源 UI：Berlin52 与自定义坐标。"""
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


def wait(expr, timeout=30):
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


def set_select(value):
    js = (
        "(() => { const s=document.querySelector('.opt-panel select');"
        " const setter=Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype,'value').set;"
        f" setter.call(s,{json.dumps(value)}); s.dispatchEvent(new Event('change',{{bubbles:true}}));"
        " return s.value; })()"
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

print("berlin select", set_select("berlin52"))
time.sleep(0.6)
print("run", click_text("开始搜索"))
print("result", wait("!!document.querySelector('.route-svg')", 40))
time.sleep(0.8)
print("dataset", ev("document.querySelector('.card .section-sub')?.innerText"))
print("stats", ev("document.querySelector('.aco-stats')?.innerText.replace(/\\n/g,' | ')"))
print("cities", ev("document.querySelectorAll('.route-svg circle').length"))
shot("aco_berlin")

print("custom select", set_select("custom"))
time.sleep(0.6)
print("textarea", ev("!!document.querySelector('.opt-panel textarea')"))
print("run custom", click_text("开始搜索"))
print("custom result", wait("document.querySelector('.aco-stats')?.innerText.includes('自定义') || document.querySelector('.route-svg')", 20))
time.sleep(0.8)
print("stats2", ev("document.querySelector('.aco-stats')?.innerText.replace(/\\n/g,' | ')"))
print("tour", ev("document.querySelector('.mono.small')?.innerText.slice(0,120)"))
shot("aco_custom")

ws.close()
httpx.get(f"{CHROME}/json/close/{target['id']}")
print("DONE")
