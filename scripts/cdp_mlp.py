"""验证 BP 神经网络在界面中出现、参数可选、能训练。"""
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


def wait(expr, timeout=20):
    start = time.time()
    while time.time() - start < timeout:
        if ev(expr):
            return True
        time.sleep(0.3)
    return False


def click_text(text, selector="button,a"):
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

click_text("鸢尾花", ".source-card")
wait("!!document.querySelector('.dataset-card')")
time.sleep(0.5)
click_text("下一步")
wait("!!document.querySelector('.algo-grid')")
time.sleep(0.8)
print("cards", ev("[...document.querySelectorAll('.algo-card .n')].map(x=>x.textContent.trim())"))
shot("mlp_algo")

print("click", click_text("BP 神经网络", ".algo-card"))
time.sleep(0.6)
print("params", ev("[...document.querySelectorAll('.param-head h3, .param-title')].map(x=>x.textContent)"))
print("hidden select", ev("!!document.querySelector('select')"))
ev("window.scrollTo(0, document.body.scrollHeight)")
time.sleep(0.5)
shot("mlp_params")

print("train", click_text("开始训练"))
ok = wait("!!document.querySelector('.result-head')", 40)
print("result", ok)
time.sleep(1.0)
shot("mlp_result")
print("headline", ev("document.querySelector('.headline h2')?.innerText || ''"))

ws.close()
httpx.get(f"{CHROME}/json/close/{target['id']}")
print("DONE")
