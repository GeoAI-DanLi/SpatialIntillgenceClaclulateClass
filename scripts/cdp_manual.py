"""为使用说明书抓取最新界面截图。"""
from __future__ import annotations

import base64
import json
import time
import urllib.parse

import httpx
import websocket

CHROME = "http://127.0.0.1:9222"
BASE = "http://127.0.0.1:8000"
OUT = "D:/QQZone/MLPackage/.shots/manual"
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
        f"(() => {{ const b=[...document.querySelectorAll('{selector}')]"
        f".find(x=>x.textContent.includes({json.dumps(text)}));"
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

print("data")
click_text("鸢尾花", ".source-card")
wait("!!document.querySelector('.dataset-card') || !!document.querySelector('.profile-row')")
time.sleep(0.8)
ev("window.scrollTo(0,0)")
shot("01_data")

print("algo")
click_text("下一步")
wait("!!document.querySelector('.algo-grid')")
time.sleep(0.8)
shot("02_algo")
ev("document.querySelector('.prediction-box')?.scrollIntoView({block:'center'})")
time.sleep(0.5)
shot("03_prediction")

print("run")
click_text("开始训练")
ok = wait("!!document.querySelector('.result-head')", 30)
print(" result", ok)
time.sleep(1.0)
ev("window.scrollTo(0,0)")
shot("04_result")
ev("document.querySelector('.output-head')?.scrollIntoView({block:'start'})")
time.sleep(0.6)
shot("05_outputs")
ev("document.querySelector('.prose')?.scrollIntoView({block:'start'})")
time.sleep(0.6)
shot("05b_explain")

runs = ev("fetch('/api/experiments').then(r=>r.json()).then(d=>d.items.map(x=>x.id))")
print("runs", runs[:2])

print("history")
ev("location.hash='#/history'")
wait("!!document.querySelector('.table, .history-row, .card')")
time.sleep(1.0)
shot("06_history")

print("knowledge")
ev("location.hash='#/knowledge'")
time.sleep(1.2)
shot("07_knowledge")

print("compare")
ev("location.hash='#/compare'")
time.sleep(2)
click_text("开始对比")
wait("!!document.querySelector('.compare-heads')", 20)
time.sleep(0.8)
shot("08_compare")

print("practice")
ev("location.hash='#/practice'")
time.sleep(1.2)
click_text("生成 3 道题")
wait("!!document.querySelector('.quiz-block')", 30)
time.sleep(0.8)
shot("09_practice")

print("assistant")
ev("location.hash='#/assistant'")
time.sleep(1.8)
shot("10_assistant")

print("share")
share = ev(f"fetch('/api/experiments/{runs[0]}/share',{{method:'POST'}}).then(r=>r.json())")
token = share["token"]
ev(f"location.hash='#/share/{token}'")
wait("!!document.querySelector('.share-banner')", 15)
time.sleep(1.0)
shot("11_share")

print("teacher")
ev("location.hash='#/workbench'")
time.sleep(1.2)
click_text("教师模式")
time.sleep(0.8)
ev("window.scrollTo(0,0)")
shot("12_teacher")

ev(f"location.hash='#/history/{runs[0]}'")
wait("!!document.querySelector('.result-head')", 20)
time.sleep(1.0)
shot("13_teacher_result")
ev("(()=>{const b=[...document.querySelectorAll('.teacher-dock button')].find(x=>x.textContent.includes('演示')); if(b) b.click(); return !!b;})()")
time.sleep(1.2)
shot("14_present")
ev("document.querySelector('.present-exit')?.click()")
time.sleep(0.5)

ws.close()
httpx.get(f"{CHROME}/json/close/{target['id']}")
print("DONE")
