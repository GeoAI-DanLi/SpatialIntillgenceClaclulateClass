import base64
import json
import sys
import time
import urllib.parse

import httpx
import websocket

url = sys.argv[1]
out = sys.argv[2]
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


call("Page.enable")
call("Runtime.enable")
call("Emulation.setDeviceMetricsOverride",
     {"width": 1440, "height": 1200, "deviceScaleFactor": 1, "mobile": False})
call("Page.navigate", {"url": url})
time.sleep(2.5)
print("hash", ev("location.hash"), "scrollY", ev("scrollY"), "inner", ev("innerHeight"))
data = call("Page.captureScreenshot", {"format": "png"})["result"]["data"]
with open(out, "wb") as f:
    f.write(base64.b64decode(data))
print("saved", out)
ws.close()
httpx.get(f"http://127.0.0.1:9222/json/close/{t['id']}")
