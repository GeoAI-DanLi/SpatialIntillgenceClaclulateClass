"""验证练习判分/错题本，以及对照页默认选择同数据集。"""
from __future__ import annotations

import base64
import json
import time
import urllib.parse

import httpx
import websocket

CHROME = "http://127.0.0.1:9222"
BASE = "http://127.0.0.1:8000"
target = httpx.put(f"{CHROME}/json/new?{urllib.parse.quote(BASE + '/#/practice', safe='')}").json()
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


def click_text(text):
    js = (
        "(() => { const b=[...document.querySelectorAll('button')]"
        ".find(x=>x.textContent.includes(" + json.dumps(text) + "));"
        " if(!b) return 'no'; b.click(); return 'ok'; })()"
    )
    return ev(js)


def shot(name):
    data = call("Page.captureScreenshot", {"format": "png"})["result"]["data"]
    with open(f"D:/QQZone/MLPackage/.shots/{name}.png", "wb") as f:
        f.write(base64.b64decode(data))


call("Page.enable")
call("Runtime.enable")
call("Emulation.setDeviceMetricsOverride",
     {"width": 1440, "height": 1100, "deviceScaleFactor": 1, "mobile": False})
time.sleep(2)

print("quiz generate", click_text("生成 3 道题"))
ok = wait("document.querySelectorAll('.quiz-option').length >= 4", 30)
print("mcq loaded", ok, "options", ev("document.querySelectorAll('.quiz-option').length"))
if ok:
    # 每题选第一个选项
    ev("""(() => {
      const blocks=[...document.querySelectorAll('.quiz-block')];
      blocks.forEach(b=>{ const o=b.querySelector('.quiz-option'); if(o) o.click(); });
      return blocks.length;
    })()""")
    time.sleep(0.3)
    print("submit", click_text("提交答案"))
    ok2 = wait("document.querySelectorAll('.wrong-item').length > 0", 10)
    print("wrong items", ev("document.querySelectorAll('.wrong-item').length"))
    print("score", ev("document.querySelector('.card .chip.chip-green')?.innerText || ''"))
    shot("p1_practice_graded")
    print("mastery", ev("document.querySelector('.mastery-row b')?.innerText || ''"))

print("compare defaults")
ev("location.hash='#/compare'")
time.sleep(2)
vals = ev("[...document.querySelectorAll('.compare-picker select')].map(s=>s.selectedOptions[0]?.textContent)")
print("selected", vals)
print("compare", click_text("开始对比"))
print("loaded", wait("!!document.querySelector('.compare-heads')", 20))
time.sleep(0.6)
shot("p1_compare_fixed")

ws.close()
httpx.get(f"{CHROME}/json/close/{target['id']}")
print("DONE")
