import base64
import json
import time
import urllib.parse

import httpx
import websocket

t = httpx.put("http://127.0.0.1:9222/json/new?about:blank").json()
ws = websocket.create_connection(t["webSocketDebuggerUrl"], timeout=30)
i = 0


def call(method, params=None):
    global i
    i += 1
    ws.send(json.dumps({"id": i, "method": method, "params": params or {}}))
    while True:
        m = json.loads(ws.recv())
        if m.get("id") == i:
            return m


def ev(expr):
    r = call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
    return r.get("result", {}).get("result", {}).get("value")


def wait(expr, timeout=15):
    start = time.time()
    while time.time() - start < timeout:
        if ev(expr):
            return True
        time.sleep(0.3)
    return False


call("Page.enable")
call("Runtime.enable")
call("Emulation.setDeviceMetricsOverride",
     {"width": 1440, "height": 1000, "deviceScaleFactor": 1, "mobile": False})
call("Page.navigate", {"url": "http://127.0.0.1:8000/#/workbench"})
time.sleep(2)
ev("localStorage.setItem('mlstudio.teacher','0'); location.reload()")
time.sleep(1.5)
ev("[...document.querySelectorAll('.source-card')].find(x=>x.textContent.includes('鸢尾花'))?.click()")
time.sleep(1.0)
ev("document.querySelector('.teacher-toggle')?.click()")
time.sleep(0.8)
ev("window.scrollTo(0,0)")
time.sleep(0.5)
print("teacher", ev("document.body.className"))
data = call("Page.captureScreenshot", {"format": "png"})["result"]["data"]
with open("D:/QQZone/MLPackage/.shots/manual/teacher_clean.png", "wb") as f:
    f.write(base64.b64decode(data))
print("saved")
ws.close()
httpx.get(f"http://127.0.0.1:9222/json/close/{t['id']}")
