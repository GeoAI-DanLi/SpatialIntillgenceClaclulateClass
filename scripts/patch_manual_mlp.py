from pathlib import Path

REPLACEMENTS = [
    ("<div><b>16</b><span>算法</span></div>", "<div><b>18</b><span>算法</span></div>"),
    ("<div><b>28</b><span>知识卡</span></div>", "<div><b>30</b><span>知识卡</span></div>"),
    ("16 个算法 + 12 个概念卡", "18 个算法 + 12 个概念卡"),
    ("（28 张卡 + 本次实验数字）", "（30 张卡 + 本次实验数字）"),
]
INSERT_BEFORE = "<h3>参数只改 1–2 个</h3>"
INSERT = (
    '<p><b>新增：BP 神经网络</b>。分类任务选「BP 神经网络」，回归任务选「BP 神经网络回归」。'
    '它由隐藏层、激活函数和反向传播组成，对特征尺度与学习率很敏感，务必先标准化；'
    '小数据上通常不如树模型稳定，适合作为非线性基线来对比。</p>\n\n        '
)

for name in ["docs/MLStudio-使用说明书.html", "docs/manual.html"]:
    path = Path(name)
    html = path.read_text(encoding="utf-8")
    for old, new in REPLACEMENTS:
        html = html.replace(old, new)
    if "新增：BP 神经网络" not in html and INSERT_BEFORE in html:
        html = html.replace(INSERT_BEFORE, INSERT + INSERT_BEFORE, 1)
    path.write_text(html, encoding="utf-8")
    print(name, "ok")
