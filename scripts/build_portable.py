"""构建 Windows 免安装分发包（学生电脑不需要装 Python）。

产物：dist_portable/MLStudio/  （可直接压缩发给学生）
      dist_portable/MLStudio-portable.zip

工作方式：
  1. 下载 Python 3.13 embeddable 包（约 11MB）；
  2. 把 Python 依赖安装到 vendor/site-packages；
  3. 复制后端、前端构建产物、启动脚本；
  4. 压缩成 zip。

用法（项目根目录）：
  python scripts/build_portable.py

注意：需要联网下载 Python 与依赖；构建一次约 3–6 分钟。
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build_portable"
OUT = ROOT / "dist_portable" / "MLStudio"
PY_VERSION = "3.13.3"
PY_URL = f"https://www.python.org/ftp/python/{PY_VERSION}/python-{PY_VERSION}-embed-amd64.zip"

START = """@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
runtime\\python.exe run.py
if errorlevel 1 pause
"""

START_LAN = """@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
runtime\\python.exe run.py --lan
if errorlevel 1 pause
"""

START_TEACHER = """@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set MLSTUDIO_MODE=teacher
runtime\\python.exe run.py
if errorlevel 1 pause
"""

START_STUDENT = """@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set MLSTUDIO_MODE=student
runtime\\python.exe run.py
if errorlevel 1 pause
"""

STUDENT_README = """ML Studio · 学生版（免安装）

1. 解压整个文件夹到任意位置（路径尽量不要带空格）。
2. 双击 start.bat。
3. 浏览器会自动打开 http://127.0.0.1:8000 ，看到界面即可开始。

说明：
- 不需要安装 Python，也不需要联网（智能助手默认离线知识库）。
- 你的数据、实验记录都保存在本文件夹的 data 目录里，换电脑时连同文件夹一起拷走即可。
- 关闭黑色命令行窗口即停止服务。
- 如果浏览器没有自动打开，手动访问 http://127.0.0.1:8000 。
- 第一次启动可能需要 5–10 秒，请耐心等待。

可选：在「智能助手 → 模型设置」里填入 API Key，即可切换成在线大模型讲解；
Key 只保存在本文件夹的 data/settings.json 里，不填也能正常使用。

课堂局域网模式（可选）：
- 教师机双击 start_lan.bat，命令行会显示形如 http://192.168.1.5:8000 的地址。
- 学生在同一局域网内用浏览器打开该地址即可，无需任何安装。
"""


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.check_call(cmd)


def main() -> None:
    if BUILD.exists():
        shutil.rmtree(BUILD)
    if OUT.exists():
        shutil.rmtree(OUT)
    BUILD.mkdir(parents=True)
    OUT.mkdir(parents=True)

    print("1/5 下载 Python embeddable")
    archive = BUILD / "python-embed.zip"
    urllib.request.urlretrieve(PY_URL, archive)
    runtime = OUT / "runtime"
    with zipfile.ZipFile(archive) as z:
        z.extractall(runtime)
    pth = next(runtime.glob("python*._pth"), runtime / "python313._pth")
    pth.write_text(
        f"{pth.stem}.zip\n.\n..\\vendor\\site-packages\n", encoding="utf-8"
    )

    print("2/5 安装 Python 依赖到 vendor/site-packages")
    site_packages = OUT / "vendor" / "site-packages"
    site_packages.mkdir(parents=True)
    lock = ROOT / "backend" / "requirements.lock.txt"
    req = lock if lock.exists() else ROOT / "backend" / "requirements.txt"
    run([
        sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-warn-script-location",
        "--target", str(site_packages), "-r", str(req),
    ])
    # pip 解压出的文件可能继承临时目录的受限权限，重置为继承权限，否则学生机器上可能读不了
    if sys.platform == "win32":
        subprocess.run(
            ["icacls", str(site_packages), "/reset", "/T", "/C", "/Q"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )

    print("3/5 复制后端与前端")
    shutil.copytree(
        ROOT / "backend" / "app", OUT / "backend" / "app",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copytree(ROOT / "frontend" / "dist", OUT / "frontend" / "dist")
    shutil.copy2(ROOT / "run.py", OUT / "run.py")
    manual = ROOT / "docs" / "MLStudio-使用说明书.html"
    if manual.exists():
        shutil.copy2(manual, OUT / "使用说明书.html")
        (OUT / "docs").mkdir(exist_ok=True)
        shutil.copy2(manual, OUT / "docs" / "MLStudio-使用说明书.html")
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    demo = ROOT / "data" / "demo_template"
    if demo.exists():
        shutil.copytree(demo, OUT / "data" / "demo_template")
    else:
        print("警告：没有 data/demo_template，学生首次打开将看不到示例记录")

    print("4/5 写入启动脚本")
    (OUT / "start.bat").write_text(START, encoding="utf-8")
    (OUT / "start_lan.bat").write_text(START_LAN, encoding="utf-8")
    (OUT / "start_teacher.bat").write_text(START_TEACHER, encoding="utf-8")
    (OUT / "start_student.bat").write_text(START_STUDENT, encoding="utf-8")
    (OUT / "使用说明.txt").write_text(STUDENT_README, encoding="utf-8")

    print("5/5 压缩")
    zip_path = ROOT / "dist_portable" / "MLStudio-portable"
    shutil.make_archive(str(zip_path), "zip", root_dir=ROOT / "dist_portable", base_dir="MLStudio")

    total = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"完成：{OUT}")
    print(f"压缩包：{zip_path}.zip（{zip_path.with_suffix('.zip').stat().st_size / 1e6:.1f} MB）")
    print(f"解压后：{total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
