"""FastAPI 入口：API + 前端静态资源。"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .config import FRONTEND_DIST, ensure_dirs
from .routes import router
from .session import is_valid, new_session_id, set_current

app = FastAPI(title="ML Studio · 机器学习教学实验平台", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def attach_session(request: Request, call_next):
    """每个浏览器一份独立会话：数据、历史互不可见。"""
    sid = request.cookies.get("mlsid")
    issue = not is_valid(sid)
    if issue:
        sid = new_session_id()
    set_current(sid)
    response = await call_next(request)
    if issue:
        response.set_cookie(
            "mlsid", sid, max_age=60 * 60 * 24 * 30, httponly=True, samesite="lax", path="/"
        )
    return response


ensure_dirs()
app.include_router(router)


@app.get("/api")
def api_root() -> dict:
    return {"name": "ML Studio", "docs": "/docs", "api": "/api/health"}


if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

_PLACEHOLDER = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>ML Studio</title><style>
body{font-family:system-ui,"Microsoft YaHei";background:#f7f6f2;color:#1b2030;
display:grid;place-items:center;min-height:100vh;margin:0}
.card{background:#fff;border:1px solid #e2ded5;border-radius:16px;padding:32px 40px;max-width:640px}
code{background:#f1eee7;padding:2px 6px;border-radius:5px}
</style></head><body><div class="card">
<h1>ML Studio 后端已启动</h1>
<p>前端还没有构建。请在 <code>frontend</code> 目录执行：</p>
<pre>npm install
npm run build</pre>
<p>然后刷新本页。开发模式可以运行 <code>npm run dev</code>（Vite 会把 /api 代理到 8000）。</p>
<p><a href="/docs">打开 API 文档</a></p>
</div></body></html>"""


@app.get("/{full_path:path}")
def spa(full_path: str):
    if full_path.startswith("api/"):
        return HTMLResponse("Not Found", status_code=404)
    dist = Path(FRONTEND_DIST)
    candidate = dist / full_path
    if full_path and candidate.is_file():
        return FileResponse(candidate)
    index = dist / "index.html"
    if index.exists():
        return FileResponse(index)
    return HTMLResponse(_PLACEHOLDER)
