from pathlib import Path

NOTE = (
    '<div class="callout warn"><b>数据多大能跑</b>默认单次上限 5 万行，'
    '加州房价（约 2.06 万行）可以直接用。2 万行以上时交叉验证会在每一折重复训练，'
    '随机森林 / SVM 会明显变慢；建议先用线性回归或决策树建基线，训练期间不要重复点击。</div>'
    '\n\n        '
)
OLD = '<h3>目标列怎么选：分类还是回归</h3>'

for name in ["docs/MLStudio-使用说明书.html", "docs/manual.html"]:
    path = Path(name)
    html = path.read_text(encoding="utf-8")
    assert OLD in html, name
    if "数据多大能跑" not in html:
        html = html.replace(OLD, NOTE + OLD, 1)
    path.write_text(html, encoding="utf-8")
    print(name, round(path.stat().st_size / 1024 / 1024, 2), "MB")
