"""教师模式验收：收起脚手架、演示布局、逐步揭示、快捷键、提纲。"""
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


def key(name: str, code: int):
    for t in ("keyDown", "keyUp"):
        call("Input.dispatchKeyEvent", {"type": t, "key": name, "code": name, "windowsVirtualKeyCode": code,
                                        "nativeVirtualKeyCode": code})


def shot(name):
    data = call("Page.captureScreenshot", {"format": "png"})["result"]["data"]
    with open(f"D:/QQZone/MLPackage/.shots/{name}.png", "wb") as f:
        f.write(base64.b64decode(data))


call("Page.enable")
call("Runtime.enable")
call("Emulation.setDeviceMetricsOverride",
     {"width": 1440, "height": 1000, "deviceScaleFactor": 1, "mobile": False})
time.sleep(2)

print("config", ev("fetch('/api/app-config').then(r=>r.json())"))
ev("localStorage.setItem('mlstudio.teacher','0'); location.reload()")
time.sleep(1.5)
print("body before", ev("document.body.className"))
print("teacher toggle", ev("(()=>{const b=document.querySelector('.teacher-toggle'); if(!b) return 'none'; b.click(); return 'ok';})()"))
time.sleep(0.6)
print("dock", ev("!!document.querySelector('.teacher-dock')"), "notes", ev("!!document.querySelector('.teacher-notes')"))
print("body", ev("document.body.className"))
shot("teacher_workbench")

runs = ev("fetch('/api/experiments').then(r=>r.json()).then(d=>d.items.map(x=>x.id))")
rid = runs[0]
ev(f"location.hash='#/history/{urllib.parse.quote(rid)}'")
print("result", wait("!!document.querySelector('.result-head')", 15))
time.sleep(0.8)
print("reveal bar", ev("!!document.querySelector('.reveal-bar')"))
print("charts at start", ev("document.querySelectorAll('.chart-grid').length"))
print("result notes", ev("!!document.querySelector('.teacher-notes')"))
shot("teacher_reveal0")

key("ArrowRight", 39)
time.sleep(0.6)
print("charts after ->", ev("document.querySelectorAll('.chart-grid').length"))
shot("teacher_reveal1")

key("ArrowRight", 39)
time.sleep(0.5)
print("side after ->2", ev("!!document.querySelector('.result-side')"))
print("diag before D", ev("[...document.querySelectorAll('.result-side h3')].some(x=>x.textContent.trim()==='诊断')"))
key("d", 68)
time.sleep(0.4)
print("diag after D", ev("[...document.querySelectorAll('.result-side h3')].some(x=>x.textContent.trim()==='诊断')"))

print("present", ev("(()=>{const b=[...document.querySelectorAll('.teacher-dock button')].find(x=>x.textContent.includes('演示')); if(!b) return 'no'; b.click(); return 'ok';})()"))
time.sleep(1.0)
print("presenting", ev("document.body.classList.contains('presenting')"),
      "topbar hidden", ev("getComputedStyle(document.querySelector('.topbar')).display"))
print("notes in dom", ev("document.querySelectorAll('.teacher-notes').length"))
print("actions hidden", ev("getComputedStyle(document.querySelector('.present-hide')).display"))
print("side display", ev("getComputedStyle(document.querySelector('.result-side')).display"))
shot("teacher_present")

print("exit", ev("(()=>{const b=document.querySelector('.present-exit'); if(!b) return 'no'; b.click(); return 'ok';})()"))
time.sleep(0.6)
print("presenting after exit", ev("document.body.classList.contains('presenting')"))

ws.close()
httpx.get(f"{CHROME}/json/close/{target['id']}")
print("DONE")
