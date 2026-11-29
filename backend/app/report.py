"""实验报告导出：HTML（自包含）与 Word。图表在服务端用 matplotlib 渲染。"""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from jinja2 import Environment, FileSystemLoader, select_autoescape  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

TEMPLATE_DIR = Path(__file__).parent / "templates"
_env = Environment(
    loader=FileSystemLoader(str(TEMPLATE_DIR)),
    autoescape=select_autoescape(["html"]),
)


def _fig_bytes(chart: dict[str, Any]) -> bytes | None:
    kind = chart.get("kind")
    data = chart.get("data") or {}
    try:
        if kind == "image":
            img = data.get("image", "")
            return base64.b64decode(img.split(",", 1)[-1])
        if kind == "confusion":
            return _confusion_png(data)
        if kind == "roc":
            return _curve_png(data, x_key="fpr", y_key="tpr", xlabel="假正率 FPR", ylabel="真正率 TPR")
        if kind == "pr":
            return _curve_png(data, x_key="recall", y_key="precision", xlabel="召回率 Recall", ylabel="精确率 Precision")
        if kind == "bar":
            return _bar_png(data)
        if kind == "line":
            return _line_png(data)
        if kind == "hist":
            return _hist_png(data)
        if kind == "scatter":
            return _scatter_png(data)
        if kind in ("calibration", "lift"):
            return _diag_line_png(data, "x", "y",
                                  "模型给出的概率" if kind == "calibration" else "检查的样本比例",
                                  "实际正例比例" if kind == "calibration" else "抓到的正例比例")
        if kind == "threshold":
            return _threshold_png(data)
        if kind == "hist2":
            return _hist2_png(data)
        if kind == "silhouette":
            return _silhouette_png(data)
        if kind == "heatmap":
            return _heatmap_png(data)
        if kind == "kdistance":
            return _kdistance_png(data)
    except Exception:  # noqa: BLE001
        return None
    return None


def _diag_line_png(data: dict, xk: str, yk: str, xlabel: str, ylabel: str) -> bytes:
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    x = data.get(xk) or []
    y = data.get(yk) or []
    ax.plot(x, y, color="#4f6df5", linewidth=1.8)
    ax.plot([0, 1], [0, 1], "--", color="#b9b2a2", linewidth=1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_axisbelow(True)
    ax.grid(alpha=0.25)
    return _save(fig)


def _threshold_png(data: dict) -> bytes:
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.plot(data.get("thresholds", []), data.get("precision", []), label="精确率", color="#4f6df5")
    ax.plot(data.get("thresholds", []), data.get("recall", []), label="召回率", color="#c07a2c")
    ax.set_xlabel("判定阈值")
    ax.set_ylabel("得分")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_axisbelow(True)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    return _save(fig)


def _hist2_png(data: dict) -> bytes:
    bins = [str(b) for b in data.get("bins", [])]
    x = np.arange(len(bins))
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    ax.bar(x - 0.2, data.get("neg", []), width=0.4, label=(data.get("labels") or ["负类"])[0], color="#a9b6f0")
    ax.bar(x + 0.2, data.get("pos", []), width=0.4, label=(data.get("labels") or ["", "正类"])[1], color="#4f6df5")
    ax.set_xticks(x)
    ax.set_xticklabels(bins, rotation=45, fontsize=7)
    ax.set_xlabel("预测的正类概率")
    ax.set_ylabel("样本数")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    return _save(fig)


def _silhouette_png(data: dict) -> bytes:
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for i, s in enumerate(data.get("series", [])):
        pts = np.asarray(s.get("points", []), dtype=float)
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=4, alpha=0.7, label=s.get("name", ""))
    if data.get("mean") is not None:
        ax.axhline(float(data["mean"]), color="#a83f36", linestyle="--", linewidth=1)
    ax.set_xlabel("样本序号")
    ax.set_ylabel("轮廓系数")
    ax.set_axisbelow(True)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7, frameon=False, ncol=3)
    return _save(fig)


def _heatmap_png(data: dict) -> bytes:
    matrix = np.asarray([[np.nan if v is None else float(v) for v in row] for row in data.get("matrix", [])])
    xs = data.get("x", [])
    ys = data.get("y", [])
    fig, ax = plt.subplots(figsize=(7.0, max(3.0, 0.28 * len(ys) + 1.6)))
    im = ax.imshow(matrix, cmap="RdBu_r" if np.nanmin(matrix) < 0 else "Blues", aspect="auto")
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(xs, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(ys)))
    ax.set_yticklabels(ys, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    return _save(fig)


def _kdistance_png(data: dict) -> bytes:
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    ax.plot(data.get("x", []), data.get("y", []), color="#4f6df5", linewidth=1.6)
    if data.get("eps") is not None:
        ax.axhline(float(data["eps"]), color="#a83f36", linestyle="--", linewidth=1,
                   label=f"eps = {data['eps']}")
        ax.legend(fontsize=8, frameon=False)
    ax.set_xlabel("样本（按距离排序）")
    ax.set_ylabel("到第 k 个邻居的距离")
    ax.set_axisbelow(True)
    ax.grid(alpha=0.25)
    return _save(fig)


def _save(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _confusion_png(data: dict) -> bytes:
    m = np.asarray(data["matrix"], dtype=float)
    labels = data.get("labels", [])
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(m, cmap="Blues")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, int(m[i, j]), ha="center", va="center",
                    color="white" if m[i, j] > m.max() * 0.6 else "#1f2433", fontsize=9)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    fig.colorbar(im, ax=ax, shrink=0.8)
    return _save(fig)


def _curve_png(data: dict, x_key: str, y_key: str, xlabel: str, ylabel: str) -> bytes:
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    for s in data.get("series", []):
        x = s.get(x_key) or []
        y = s.get(y_key) or []
        label = s.get("name", "")
        if s.get("auc") is not None:
            label += f" (AUC={s['auc']:.3f})"
        if s.get("ap") is not None:
            label += f" (AP={s['ap']:.3f})"
        ax.plot(x, y, linewidth=1.6, label=label)
    if x_key == "fpr":
        ax.plot([0, 1], [0, 1], "--", color="#b9b3a6", linewidth=1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    if data.get("series"):
        ax.legend(fontsize=8, frameon=False, loc="lower left" if x_key == "fpr" else "lower left")
    return _save(fig)


def _bar_png(data: dict) -> bytes:
    items = data.get("items", [])
    names = [str(i["name"]) for i in items]
    vals = [float(i["value"]) for i in items]
    horiz = bool(data.get("horizontal"))
    fig, ax = plt.subplots(figsize=(6.0, max(3.0, 0.32 * len(items) + 1.4)))
    if horiz:
        ax.barh(names, vals, color="#4f6df5", height=0.62)
        ax.set_xlabel(data.get("xLabel", ""))
        ax.tick_params(labelsize=8)
    else:
        ax.bar(names, vals, color="#4f6df5", width=0.6)
        ax.set_ylabel(data.get("xLabel", ""))
        ax.tick_params(labelsize=8, axis="x", rotation=20)
    ax.set_axisbelow(True)
    ax.grid(axis="x" if horiz else "y", alpha=0.25)
    return _save(fig)


def _line_png(data: dict) -> bytes:
    x = data.get("x") or list(range(1, 1 + len((data.get("series") or [{}])[0].get("values", []))))
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for s in data.get("series", []):
        y = [np.nan if v is None else float(v) for v in s.get("values", [])]
        ax.plot(x, y, marker="o", markersize=3.4, linewidth=1.6, label=s.get("name", ""))
    ax.set_xlabel(data.get("xLabel", ""))
    ax.set_ylabel(data.get("yLabel", ""))
    if data.get("yMin") is not None:
        ax.set_ylim(bottom=data["yMin"], top=data.get("yMax") or None)
    ax.set_axisbelow(True)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    return _save(fig)


def _hist_png(data: dict) -> bytes:
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.bar([str(b) for b in data.get("bins", [])], data.get("counts", []), width=0.8, color="#6b8f71")
    ax.set_xlabel(data.get("xLabel", ""))
    ax.set_ylabel(data.get("yLabel", ""))
    ax.tick_params(labelsize=7, axis="x", rotation=45)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    return _save(fig)


def _scatter_png(data: dict) -> bytes:
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    for s in data.get("series", []):
        pts = np.asarray(s.get("points", []), dtype=float)
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=12, alpha=0.65, label=s.get("name", ""))
    diag = data.get("diagonal")
    if diag:
        ax.plot([diag[0][0], diag[1][0]], [diag[0][1], diag[1][1]], "--", color="#b9b3a6", linewidth=1)
    if data.get("zeroLine"):
        ax.axhline(0, color="#b9b3a6", linewidth=1, linestyle="--")
    ax.set_xlabel(data.get("xLabel", ""))
    ax.set_ylabel(data.get("yLabel", ""))
    ax.set_axisbelow(True)
    ax.grid(alpha=0.2)
    return _save(fig)


def _fmt(value, fmt: str) -> str:
    if value is None:
        return "—"
    if fmt == "percent":
        return f"{float(value) * 100:.1f}%"
    if fmt == "int":
        return str(int(value))
    return f"{float(value):.3f}"


def _md(text: str) -> str:
    import html as _html
    import re as _re

    safe = _html.escape(text)
    safe = _re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)
    safe = _re.sub(r"`(.+?)`", r"<code>\1</code>", safe)
    blocks = [b.strip() for b in safe.split("\n\n") if b.strip()]
    out = []
    for b in blocks:
        lines = b.split("\n")
        if all(line.startswith("- ") for line in lines if line.strip()):
            out.append("<ul>" + "".join(f"<li>{line[2:]}</li>" for line in lines) + "</ul>")
        else:
            out.append("<p>" + "<br>".join(lines) + "</p>")
    return "".join(out)


def _report_context(result: dict[str, Any]) -> dict[str, Any]:
    charts = []
    for c in result.get("charts", []):
        png = _fig_bytes(c)
        charts.append({
            "title": c.get("title"),
            "guide": c.get("guide"),
            "image": base64.b64encode(png).decode("ascii") if png else None,
        })
    metrics = [
        {"label": c["label"], "value": _fmt(c["value"], c["format"]), "hint": c.get("hint", "")}
        for c in result["metrics"]["cards"]
    ]
    exp = result["explanation"]
    return {
        "result": result,
        "charts": charts,
        "metrics": metrics,
        "params": [{"key": k, "value": "不限制" if v is None else v}
                   for k, v in result["config"]["params"].items()],
        "pre": result["config"]["preprocessing"],
        "diagnostics": exp["diagnostics"],
        "sections": exp["sections"],
        "sections_html": [{"title": s["title"], "body": _md(s["body"])} for s in exp["sections"]],
        "next_steps": exp["next_steps"],
        "worksheet": result.get("worksheet") or "",
        "tables": result.get("tables", {}).get("items", []),
        "model": result.get("model") or {},
        "generated": result["created_at"],
    }


def build_html(result: dict[str, Any]) -> str:
    tpl = _env.get_template("report.html")
    return tpl.render(**_report_context(result))


def build_docx(result: dict[str, Any]) -> bytes:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    ctx = _report_context(result)
    doc = Document()

    style = doc.styles["Normal"]
    style.font.name = "微软雅黑"
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")

    title = doc.add_heading(f"机器学习实验报告 · {result['algorithm']['name']}", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    doc.add_paragraph(
        f"数据集：{result['dataset']['name']}　|　算法：{result['algorithm']['name']}　|　"
        f"时间：{ctx['generated']}　|　耗时：{result['timing']['total_ms']} ms"
    )

    doc.add_heading("一、结论", level=1)
    p = doc.add_paragraph()
    run = p.add_run(result["explanation"]["headline"])
    run.bold = True
    run.font.size = Pt(12)
    doc.add_paragraph(result["explanation"]["summary"])

    doc.add_heading("二、指标", level=1)
    table = doc.add_table(rows=1, cols=3)
    table.style = "Light Grid Accent 1"
    hdr = table.rows[0].cells
    hdr[0].text, hdr[1].text, hdr[2].text = "指标", "数值", "说明"
    for m in ctx["metrics"]:
        row = table.add_row().cells
        row[0].text, row[1].text, row[2].text = m["label"], m["value"], m.get("hint", "")

    doc.add_heading("三、实验配置", level=1)
    doc.add_paragraph(
        f"目标列：{result['config']['target'] or '（无监督）'}　"
        f"特征数：{len(result['config']['features'])}　"
        f"训练/测试：{result['config']['n_train']}/{result['config']['n_test']}　"
        f"标准化：{ctx['pre']['scaling']}　缺失值：{ctx['pre']['missing']}　随机种子：{ctx['pre']['seed']}"
    )
    doc.add_paragraph("参数：" + "；".join(f"{p['key']}={p['value']}" for p in ctx["params"]))

    doc.add_heading("四、图表与解读", level=1)
    for c in ctx["charts"]:
        doc.add_heading(c["title"], level=2)
        if c["image"]:
            doc.add_picture(io.BytesIO(base64.b64decode(c["image"])), width=Inches(5.8))
        if c["guide"]:
            gp = doc.add_paragraph()
            gr = gp.add_run("怎么看：" + c["guide"])
            gr.font.size = Pt(9)
            gr.font.color.rgb = RGBColor(0x55, 0x5B, 0x6B)

    doc.add_heading("五、文字解读", level=1)
    for s in ctx["sections"]:
        doc.add_heading(s["title"], level=2)
        for block in s["body"].split("\n\n"):
            doc.add_paragraph(block.replace("**", ""))

    if ctx.get("worksheet"):
        doc.add_heading("实验任务单", level=2)
        for block in ctx["worksheet"].split("\n"):
            doc.add_paragraph(block)

    doc.add_heading("六、诊断与建议", level=1)
    for d in ctx["diagnostics"]:
        p = doc.add_paragraph(style="List Bullet")
        r = p.add_run(f"[{d['level']}] {d['title']}：")
        r.bold = True
        p.add_run(d["detail"] + " 建议：" + d["advice"])

    if ctx["tables"]:
        doc.add_heading("七、数据与模型明细", level=1)
        for t in ctx["tables"]:
            doc.add_heading(t["title"], level=2)
            if t.get("kind") == "text":
                doc.add_paragraph("\n".join(str(r.get("line", "")) for r in t["rows"]))
            else:
                cols = t["columns"]
                table = doc.add_table(rows=1, cols=len(cols))
                table.style = "Light Grid Accent 1"
                for i, c in enumerate(cols):
                    table.rows[0].cells[i].text = c["label"]
                for row in t["rows"][:30]:
                    cells = table.add_row().cells
                    for i, c in enumerate(cols):
                        v = row.get(c["key"])
                        cells[i].text = "—" if v is None else str(v)
            if t.get("note"):
                gp = doc.add_paragraph()
                gr = gp.add_run("说明：" + t["note"])
                gr.font.size = Pt(8.5)
                gr.font.color.rgb = RGBColor(0x55, 0x5B, 0x6B)

    doc.add_heading("八、下一步", level=1)
    for s in ctx["next_steps"]:
        doc.add_paragraph(s, style="List Number")

    doc.add_paragraph("本报告由 ML Studio 自动生成；所有数字来自本次实验的实际计算结果。")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
