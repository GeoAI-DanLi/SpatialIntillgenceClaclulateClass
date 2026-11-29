"""把模板里的截图转成 JPEG 并内嵌，产出单文件 HTML 使用说明书。"""
from __future__ import annotations

import base64
import io
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "docs" / "manual_template.html"
OUT = ROOT / "docs" / "MLStudio-使用说明书.html"

# key -> (源文件, 目标宽度)
IMAGES: dict[str, tuple[Path, int]] = {
    "01_data": (ROOT / ".shots/manual/01_data.png", 1200),
    "02_algo": (ROOT / ".shots/manual/02_algo.png", 1200),
    "guard": (ROOT / "docs/assets/target-guard.png", 1200),
    "pred": (ROOT / ".shots/manual/03_prediction_crop.jpg", 420),
    "04_result": (ROOT / ".shots/manual/04_result.png", 1200),
    "05_outputs": (ROOT / ".shots/manual/05_outputs.png", 1200),
    "05b_explain": (ROOT / ".shots/manual/05b_explain.png", 1200),
    "06_history": (ROOT / ".shots/manual/06_history.png", 1200),
    "07_knowledge": (ROOT / ".shots/manual/07_knowledge.png", 1200),
    "08_compare": (ROOT / ".shots/manual/08_compare.png", 1200),
    "09_practice": (ROOT / ".shots/manual/09_practice.png", 1200),
    "10_assistant": (ROOT / ".shots/manual/10_assistant.png", 1200),
    "11_share": (ROOT / ".shots/manual/11_share.png", 1200),
    "l3": (ROOT / "docs/assets/l3.png", 1200),
    "teacher_workbench": (ROOT / ".shots/manual/teacher_clean.png", 1200),
    "teacher_result": (ROOT / ".shots/manual/13_teacher_result.png", 1200),
    "present": (ROOT / "docs/assets/teacher-present.png", 1200),
}


def encode(path: Path, width: int) -> str:
    img = Image.open(path)
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    if img.width > width:
        img = img.resize((width, int(img.height * width / img.width)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=82, optimize=True, progressive=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    html = TEMPLATE.read_text(encoding="utf-8")
    total = 0
    for key, (path, width) in IMAGES.items():
        if not path.exists():
            raise SystemExit(f"缺少截图：{path}")
        uri = encode(path, width)
        total += len(uri)
        html = html.replace(f"manual_assets/{key}.jpg", uri)
    leftover = [line for line in html.splitlines() if "manual_assets/" in line]
    if leftover:
        raise SystemExit("还有未替换的图片：" + leftover[0][:120])
    OUT.write_text(html, encoding="utf-8")
    print(f"完成：{OUT}")
    print(f"大小：{OUT.stat().st_size / 1024 / 1024:.2f} MB（图片约 {total / 1024 / 1024:.2f} MB）")


if __name__ == "__main__":
    main()
