"""验证设置持久化：保存 Key → 刷新 → 自动导入 → 清除。"""
from __future__ import annotations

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


def wait(expr, timeout=15):
    start = time.time()
    while time.time() - start < timeout:
        if ev(expr):
            return True
        time.sleep(0.3)
    return False


def click_text(text):
    js = (
        "(() => { const b=[...document.querySelectorAll('button')]"
        ".find(x=>x.textContent.includes(" + json.dumps(text) + "));"
        " if(!b) return 'no'; b.click(); return 'ok'; })()"
    )
    return ev(js)


call("Page.enable")
call("Runtime.enable")
call("Emulation.setDeviceMetricsOverride",
     {"width": 1440, "height": 1100, "deviceScaleFactor": 1, "mobile": False})
time.sleep(2)

print("open", click_text("模型设置"))
print("panel", wait("!!document.querySelector('.settings-panel')", 10))
ev(
    "(() => { const i=document.querySelector('.settings-panel input[type=password]');"
    " const setter=Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype,'value').set;"
    " setter.call(i,'sk-persist-ui-test-123456'); i.dispatchEvent(new Event('input',{bubbles:true}));"
    " return i.value.length; })()"
)
time.sleep(0.3)
print("save", click_text("保存并应用"))
print("saved status", wait("document.querySelector('.settings-status')?.innerText.includes('已保存到本机')", 10))
print("status text", ev("document.querySelector('.settings-status')?.innerText"))

print("reload")
call("Page.reload", {"ignoreCache": True})
time.sleep(2)
print("open again", click_text("模型设置"))
wait("!!document.querySelector('.settings-panel')", 10)
print("after reload", ev("document.querySelector('.settings-status')?.innerText"))
print("placeholder", ev("document.querySelector('.settings-panel input[type=password]')?.placeholder"))

print("clear", click_text("清除 Key"))
print("cleared", wait("document.querySelector('.settings-status')?.innerText.includes('还没有保存')", 10))
print("final", ev("document.querySelector('.settings-status')?.innerText"))

ws.close()
httpx.get(f"{CHROME}/json/close/{target['id']}")
print("DONE")
