"""一键启动：起后端并自动打开浏览器。

用法：
    python run.py                 # 仅本机访问
    python run.py --lan           # 局域网访问（学生用浏览器连教师机）
    python run.py --lan --port 8100
"""
from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend"))

import uvicorn  # noqa: E402

from app.main import app  # noqa: E402


def lan_ips() -> list[str]:
    ips: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and not ip.startswith("169.254."):
                ips.add(ip)
    except OSError:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.5)
        s.connect(("223.5.5.5", 80))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    return sorted(ips)


def main() -> None:
    parser = argparse.ArgumentParser(description="ML Studio 启动器")
    parser.add_argument("--lan", action="store_true", help="允许局域网内其他电脑访问")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args()

    host = "0.0.0.0" if args.lan else "127.0.0.1"
    local_url = f"http://127.0.0.1:{args.port}"

    if not (ROOT / "frontend" / "dist" / "index.html").exists():
        print("提示：前端尚未构建，页面会显示后端占位页。")
        print("     在 frontend 目录执行：npm install && npm run build")

    print("=" * 58)
    print(" ML Studio · 机器学习教学实验平台")
    print(f" 本机访问：{local_url}")
    if args.lan:
        ips = lan_ips()
        if ips:
            print(" 学生访问（同一局域网）：")
            for ip in ips:
                print(f"   http://{ip}:{args.port}")
        else:
            print(" 未找到局域网地址，请用 ipconfig 查看本机 IPv4 地址。")
        print(" 提示：Windows 首次运行如弹出防火墙提示，请勾选“专用网络”并允许。")
    print(" Ctrl+C 停止服务")
    print("=" * 58)

    def open_when_ready() -> None:
        if args.no_browser:
            return
        for _ in range(80):
            try:
                with urllib.request.urlopen(f"{local_url}/api/health", timeout=1) as resp:
                    if resp.status == 200:
                        webbrowser.open(local_url)
                        return
            except Exception:  # noqa: BLE001
                time.sleep(0.25)

    threading.Thread(target=open_when_ready, daemon=True).start()
    uvicorn.run(app, host=host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
