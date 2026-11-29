"""离线重打包：复用已有便携包里的 Python/vendor，只替换应用代码与演示数据。

用途：网络不稳定、无法重新下载 Python 时，快速产出包含最新 backend/frontend 的 zip。

用法：python scripts/repack_portable.py
"""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist_portable"
ZIP = DIST / "MLStudio-portable.zip"
TMP = ROOT / "build_portable" / "repack"


def main() -> None:
    if not ZIP.exists():
        raise SystemExit("没有旧包可复用；请先运行 build_portable.py")
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)

    print("1/4 解包旧版本（保留 runtime/vendor）")
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(TMP)
    pkg = TMP / "MLStudio"

    print("2/4 替换 backend / frontend / run.py")
    shutil.rmtree(pkg / "backend" / "app")
    shutil.copytree(
        ROOT / "backend" / "app", pkg / "backend" / "app",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.rmtree(pkg / "frontend" / "dist")
    shutil.copytree(ROOT / "frontend" / "dist", pkg / "frontend" / "dist")
    shutil.copy2(ROOT / "run.py", pkg / "run.py")
    manual = ROOT / "docs" / "MLStudio-使用说明书.html"
    if manual.exists():
        shutil.copy2(manual, pkg / "使用说明书.html")
        (pkg / "docs").mkdir(exist_ok=True)
        shutil.copy2(manual, pkg / "docs" / "MLStudio-使用说明书.html")

    print("3/4 替换演示数据并清理会话")
    demo = pkg / "data" / "demo_template"
    if demo.exists():
        shutil.rmtree(demo)
    shutil.copytree(ROOT / "data" / "demo_template", demo)
    for name in ("sessions", "shares"):
        target = pkg / "data" / name
        if target.exists():
            shutil.rmtree(target)
    settings = pkg / "data" / "settings.json"
    if settings.exists():
        settings.unlink()

    teacher = pkg / "start_teacher.bat"
    teacher.write_text(
        "@echo off\nchcp 65001 >nul\ncd /d \"%~dp0\"\nset PYTHONIOENCODING=utf-8\n"
        "set MLSTUDIO_MODE=teacher\nruntime\\python.exe run.py\nif errorlevel 1 pause\n",
        encoding="utf-8",
    )
    student = pkg / "start_student.bat"
    student.write_text(
        "@echo off\nchcp 65001 >nul\ncd /d \"%~dp0\"\nset PYTHONIOENCODING=utf-8\n"
        "set MLSTUDIO_MODE=student\nruntime\\python.exe run.py\nif errorlevel 1 pause\n",
        encoding="utf-8",
    )

    print("4/4 压缩")
    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(pkg.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(TMP).as_posix())

    shutil.rmtree(DIST / "MLStudio", ignore_errors=True)
    shutil.copytree(pkg, DIST / "MLStudio")

    size = ZIP.stat().st_size / 1024 / 1024
    print(f"完成：{ZIP}（{size:.1f} MB）")


if __name__ == "__main__":
    main()
