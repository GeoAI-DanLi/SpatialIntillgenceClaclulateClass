"""ACO 页面 → AI 助教：上下文芯片、自动提问、离线回答带数字。"""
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


def wait(expr, timeout=25):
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
     {"width": 1440, "height": 1100, "deviceScaleFactor": 1, "mobile": False})
time.sleep(2)

print("run", click_text("开始搜索"))
print("result", wait("!!document.querySelector('.route-svg')", 30))
time.sleep(0.6)
print("ai buttons", ev("[...document.querySelectorAll('button')].map(x=>x.textContent).filter(x=>x.includes('讲解这次搜索')||x.includes('系统讲原理'))"))
print("ask", click_text("讲解这次搜索"))
print("assistant", wait("location.hash==='#/assistant'", 10))
ok = wait("document.body.innerText.includes('移除上下文')", 15)
print("context chip", ok)
ok2 = wait("document.body.innerText.includes('3.58') || document.body.innerText.includes('最近邻')", 20)
print("answer", ok2)
print("snippet", ev("[...document.querySelectorAll('.msg:not(.me) .bubble')].slice(-1)[0]?.innerText.slice(0,220)"))
shot("aco_ai")
ws.close()
httpx.get(f"{CHROME}/json/close/{target['id']}")
print("DONE")
