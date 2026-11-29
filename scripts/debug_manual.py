import json
import time
import urllib.parse

import httpx
import websocket

url = "http://127.0.0.1:8021/manual.html#t3"
t = httpx.put("http://127.0.0.1:9222/json/new?" + urllib.parse.quote(url, safe="")).json()
ws = websocket.create_connection(t["webSocketDebuggerUrl"], timeout=30)
i = 0


def ev(expr):
    global i
    i += 1
    ws.send(json.dumps({"id": i, "method": "Runtime.evaluate",
                        "params": {"expression": expr, "returnByValue": True, "awaitPromise": True}}))
    while True:
        m = json.loads(ws.recv())
        if m.get("id") == i:
            return m.get("result", {}).get("result", {}).get("value")


time.sleep(2)
print("url", ev("location.href"))
print("hash", ev("location.hash"))
print("scrollY", ev("scrollY"), "inner", ev("innerHeight"), "doc", ev("document.documentElement.scrollHeight"))
print("teacher hidden", ev("document.getElementById('book-teacher').hidden"))
print("student hidden", ev("document.getElementById('book-student').hidden"))
print("t3 rect", ev("JSON.stringify(document.getElementById('t3').getBoundingClientRect())"))
print("text len", ev("document.body.innerText.length"))
print("top element", ev("document.elementFromPoint(720,300)?.className"))
ws.close()
httpx.get(f"http://127.0.0.1:9222/json/close/{t['id']}")
