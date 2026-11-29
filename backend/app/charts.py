"""图表数据构造：只产出数据，渲染交给前端 ECharts（决策边界用服务端 PNG）。"""
from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _chart(cid: str, kind: str, title: str, guide: str, data: dict[str, Any], **kw) -> dict:
    base = {"id": cid, "kind": kind, "title": title, "guide": guide, "data": data}
    base.update(kw)
    return base


def _round_list(arr, nd: int = 4) -> list:
    return [None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), nd) for v in arr]


# ---------------------------------------------------------------- 分类

def confusion_chart(matrix: list[list[int]], labels: list[str]) -> dict:
    m = np.asarray(matrix, dtype=float)
    row_sum = m.sum(axis=1, keepdims=True)
    norm = np.divide(m, row_sum, out=np.zeros_like(m), where=row_sum > 0)
    return _chart(
        "confusion", "confusion", "混淆矩阵",
        "每一行是真实类别，每一列是模型预测。对角线是判对的，非对角线是判错的。"
        "看两个方向：① 哪一类最常被认错（行里最大的非对角格）；② 哪一类最容易被别的类“吸走”（列里的大格）。"
        "括号里的百分比是“占该真实类别的比例”，比原始个数更能反映严重程度。",
        {"labels": labels, "matrix": matrix, "normalized": [[round(v, 4) for v in row] for row in norm]},
    )


def roc_chart(y_true, proba, classes: list[str]) -> dict | None:
    from sklearn.metrics import roc_auc_score, roc_curve

    series = []
    y_true = np.asarray(y_true)
    try:
        if proba.shape[1] == 2:
            fpr, tpr, _ = roc_curve(y_true, proba[:, 1])
            auc = roc_auc_score(y_true, proba[:, 1])
            series.append({"name": f"{classes[1]} vs 其余", "fpr": _round_list(fpr), "tpr": _round_list(tpr), "auc": round(float(auc), 4)})
        else:
            for i, name in enumerate(classes):
                binary = (y_true == i).astype(int)
                if binary.sum() == 0 or binary.sum() == len(binary):
                    continue
                fpr, tpr, _ = roc_curve(binary, proba[:, i])
                auc = roc_auc_score(binary, proba[:, i])
                idx = np.linspace(0, len(fpr) - 1, min(120, len(fpr))).astype(int)
                series.append({
                    "name": name, "fpr": _round_list(fpr[idx]), "tpr": _round_list(tpr[idx]),
                    "auc": round(float(auc), 4),
                })
    except ValueError:
        return None
    if not series:
        return None
    return _chart(
        "roc", "roc", "ROC 曲线",
        "横轴是“误报率”，纵轴是“召回率”：每放弃一点误报，你能多抓回多少正例。"
        "曲线越贴左上角越好，随机猜测是对角线。AUC 是曲线下面积，0.5 等于瞎猜、1.0 是完美。"
        "注意：类别很不平衡时 ROC 会过于乐观，请同时看 PR 曲线。",
        {"series": series},
    )


def pr_chart(y_true, proba, classes: list[str]) -> dict | None:
    from sklearn.metrics import average_precision_score, precision_recall_curve

    series = []
    y_true = np.asarray(y_true)
    try:
        if proba.shape[1] == 2:
            prec, rec, _ = precision_recall_curve(y_true, proba[:, 1])
            ap = average_precision_score(y_true, proba[:, 1])
            series.append({"name": classes[1], "precision": _round_list(prec), "recall": _round_list(rec), "ap": round(float(ap), 4)})
        else:
            for i, name in enumerate(classes):
                binary = (y_true == i).astype(int)
                if binary.sum() == 0 or binary.sum() == len(binary):
                    continue
                prec, rec, _ = precision_recall_curve(binary, proba[:, i])
                ap = average_precision_score(binary, proba[:, i])
                idx = np.linspace(0, len(prec) - 1, min(120, len(prec))).astype(int)
                series.append({
                    "name": name, "precision": _round_list(prec[idx]),
                    "recall": _round_list(rec[idx]), "ap": round(float(ap), 4),
                })
    except ValueError:
        return None
    if not series:
        return None
    return _chart(
        "pr", "pr", "精确率-召回率曲线",
        "横轴召回率（抓回了多少正例），纵轴精确率（抓回来的里有多少是真的）。"
        "曲线越靠右上越好；AP 是平均精确率，类别不平衡时它比 ROC 更能暴露问题。"
        "如果正例很少，一条“看起来还行”的 PR 曲线可能只比随机猜高一点点。",
        {"series": series},
    )


# ---------------------------------------------------------------- 通用

def importance_chart(names: list[str], values: list[float], method: str) -> dict:
    items = sorted(
        [{"name": n, "value": round(float(v), 4)} for n, v in zip(names, values)],
        key=lambda d: abs(d["value"]),
    )[-20:]
    tips = {
        "coef": "线性模型的系数：正号表示该特征越大越倾向正类，绝对值越大影响越强。注意系数大小受特征量纲影响，标准化后才能比较。",
        "impurity": "基于不纯度下降的重要性：某特征在所有树里让“混在一起”减少得越多，越重要。它对高基数特征（取值很多）有偏爱，别完全当真。",
        "permutation": "置换重要性：把某一列随机打乱，看模型分数掉多少。掉得越多越重要，不依赖模型内部结构，但重复次数少时会有波动。",
    }
    return _chart(
        "importance", "bar", "特征重要性",
        tips.get(method, "") + " 只展示绝对值最大的 20 个特征。重要不等于因果：它只说明模型在用它。",
        {"items": items, "horizontal": True, "xLabel": "重要性"},
        method=method,
    )


def learning_curve_chart(sizes, train_scores, test_scores, scoring_label: str) -> dict:
    return _chart(
        "learning_curve", "line", "学习曲线",
        "横轴是训练样本数，两条线分别是训练集与验证集得分。"
        "两条线都低且靠近 → 欠拟合；训练高、验证低且中间有缝 → 过拟合，加数据可能有用；"
        "验证线还在上升 → 继续加样本还有收益；验证线已经平了 → 加数据不如换模型或加特征。",
        {
            "x": [int(s) for s in sizes],
            "xLabel": "训练样本数",
            "yLabel": scoring_label,
            "series": [
                {"name": "训练集", "values": _round_list(train_scores)},
                {"name": "交叉验证", "values": _round_list(test_scores)},
            ],
            "yMin": 0,
            "yMax": 1.05 if scoring_label == "准确率" else None,
        },
    )


def class_distribution_chart(labels: list[str], counts: list[int]) -> dict:
    return _chart(
        "class_distribution", "bar", "测试集类别分布",
        "先看这张图再看任何指标：如果某一类占了绝大多数，准确率会被它“撑”得很高。"
        "这也是判断该不该看 F1 / 召回率 / PR 曲线的依据。",
        {"items": [{"name": l, "value": int(c)} for l, c in zip(labels, counts)],
         "horizontal": False, "xLabel": "样本数"},
    )


# ---------------------------------------------------------------- 回归

def regression_scatter_chart(y_true, y_pred) -> dict:
    pts = [[round(float(p), 4), round(float(t), 4)] for p, t in zip(y_pred, y_true)][:3000]
    lo = float(min(np.min(y_true), np.min(y_pred)))
    hi = float(max(np.max(y_true), np.max(y_pred)))
    return _chart(
        "pred_vs_true", "scatter", "预测值 vs 真实值",
        "每个点是一个样本：横轴是模型预测，纵轴是真实值。理想情况下点应贴着 45° 虚线。"
        "点整体在虚线之上 → 系统性低估；在虚线之下 → 系统性高估；"
        "点散得很开 → 误差大；两端翘起或压平 → 模型在极端值上失效。",
        {"series": [{"name": "样本", "points": pts}],
         "xLabel": "预测值", "yLabel": "真实值", "diagonal": [[lo, hi], [lo, hi]]},
    )


def residual_chart(y_true, y_pred) -> list[dict]:
    resid = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    counts, edges = np.histogram(resid, bins=min(30, max(8, len(resid) // 10)))
    centers = [round(float((edges[i] + edges[i + 1]) / 2), 4) for i in range(len(counts))]
    pts = [[round(float(p), 4), round(float(t), 4)] for p, t in zip(y_pred, resid)][:3000]
    return [
        _chart(
            "residual_hist", "hist", "残差分布",
            "残差 = 真实值 − 预测值。理想形状是以 0 为中心的钟形。"
            "整体偏移说明模型有系统偏差；双峰说明可能有漏掉的类别型因素；长尾说明少数样本误差极大。",
            {"bins": centers, "counts": [int(c) for c in counts], "xLabel": "残差", "yLabel": "样本数"},
        ),
        _chart(
            "residual_scatter", "scatter", "残差 vs 预测值",
            "看有没有“喇叭口”：预测值越大残差越分散，说明误差随量级放大（异方差）。"
            "如果出现明显的曲线形状，说明线性模型没抓住非线性关系。",
            {"series": [{"name": "样本", "points": pts}], "xLabel": "预测值", "yLabel": "残差", "zeroLine": True},
        ),
    ]


# ---------------------------------------------------------------- 聚类 / 降维

def scatter_series(points: list[list[float]], labels: list[str], centers: list[list[float]] | None = None,
                   x_label: str = "成分 1", y_label: str = "成分 2") -> dict:
    groups: dict[str, list[list[float]]] = {}
    for p, lab in zip(points, labels):
        groups.setdefault(str(lab), []).append([round(float(p[0]), 4), round(float(p[1]), 4)])
    series = [{"name": k, "points": v} for k, v in groups.items()]
    data = {"series": series, "xLabel": x_label, "yLabel": y_label}
    if centers is not None and len(centers):
        data["centers"] = [[round(float(c[0]), 4), round(float(c[1]), 4)] for c in centers]
    return data


def cluster_scatter_chart(data: dict) -> dict:
    return _chart(
        "cluster_scatter", "scatter", "聚类结果（二维投影）",
        "颜色是算法分出的簇。看三件事：簇之间是否真的分开、有没有被硬塞进某一簇的“桥”、"
        "以及 DBSCAN 标出的噪声点（灰色）是否合理。二维图只是投影，高维空间里的结构可能不同。",
        data,
    )


def elbow_chart(ks: list[int], inertias: list[float], silhouettes: list[float | None]) -> dict:
    return _chart(
        "elbow", "line", "k 的选择：肘部法与轮廓系数",
        "左轴是簇内平方和（inertia）：k 越大它一定越小，所以不能只看它变小。"
        "找“下降突然变缓”的拐点（肘部）。轮廓系数越高越好，它衡量“簇内紧、簇间远”，"
        "一般 >0.5 算结构清晰，<0.25 说明簇之间边界模糊。",
        {
            "x": ks, "xLabel": "簇数 k", "yLabel": "指标值",
            "series": [
                {"name": "簇内平方和", "values": _round_list(inertias), "axis": 1},
                {"name": "轮廓系数", "values": [None if v is None else round(float(v), 4) for v in silhouettes], "axis": 2},
            ],
        },
    )


def pca_variance_chart(evr: list[float], cumulative: list[float]) -> list[dict]:
    labels = [f"PC{i + 1}" for i in range(len(evr))]
    return [
        _chart(
            "pca_variance", "bar", "各主成分解释的方差",
            "每根柱子是某个主成分“吃下”了多少原始信息量。第一根通常最大：数据里最主要的差异方向。",
            {"items": [{"name": l, "value": round(float(v), 4)} for l, v in zip(labels, evr)],
             "horizontal": False, "xLabel": "解释方差比例"},
        ),
        _chart(
            "pca_cumulative", "line", "累计解释方差",
            "把前 k 个主成分的方差加起来。常用“累计达到 80%~90%”来决定保留几个成分。"
            "如果前两个成分加起来很低（比如 <40%），二维散点图就不能代表整体结构。",
            {"x": list(range(1, len(cumulative) + 1)), "xLabel": "主成分个数", "yLabel": "累计解释方差",
             "series": [{"name": "累计", "values": [round(float(v), 4) for v in cumulative]}],
             "yMin": 0, "yMax": 1.05},
        ),
    ]


def projection_scatter_chart(points: list[list[float]], labels: list[str], x_label: str, y_label: str) -> dict:
    return _chart(
        "projection", "scatter", "二维投影",
        "颜色是真实标签（不是模型预测）。看同类是否聚在一起、异类是否分开。"
        "t-SNE 的簇间距离没有意义，只能看“谁和谁是邻居”；PCA 的距离有线性含义，但只保留了两个方向。",
        scatter_series(points, labels, x_label=x_label, y_label=y_label),
    )


# ---------------------------------------------------------------- 决策边界（PNG）

def boundary_png(pipeline, X2: np.ndarray, y: np.ndarray, classes: list[str],
                 x_label: str, y_label: str, feature_names: list[str] | None = None) -> dict:
    x_min, x_max = float(X2[:, 0].min()), float(X2[:, 0].max())
    y_min, y_max = float(X2[:, 1].min()), float(X2[:, 1].max())
    pad_x = (x_max - x_min) * 0.06 + 1e-9
    pad_y = (y_max - y_min) * 0.06 + 1e-9
    xx, yy = np.meshgrid(
        np.linspace(x_min - pad_x, x_max + pad_x, 120),
        np.linspace(y_min - pad_y, y_max + pad_y, 120),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    names = feature_names or [x_label, y_label]
    Z = pipeline.predict(pd.DataFrame(grid, columns=names))
    Z = np.asarray(Z).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(5.6, 4.4), dpi=150)
    n_cls = len(np.unique(y))
    cmap_bg = ListedColormap(plt.cm.Set3(np.linspace(0, 1, max(n_cls, 2))))
    ax.contourf(xx, yy, Z, alpha=0.28, cmap=cmap_bg, levels=np.arange(n_cls + 1) - 0.5)
    colors = plt.cm.Set1(np.linspace(0, 1, max(n_cls, 2)))
    for i, name in enumerate(classes):
        mask = y == i
        ax.scatter(X2[mask, 0], X2[mask, 1], s=16, color=colors[i % len(colors)],
                   edgecolor="white", linewidth=0.4, label=str(name), alpha=0.9)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="best", fontsize=8, frameon=False)
    for spine in ax.spines.values():
        spine.set_color("#d9d6cf")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return _chart(
        "boundary", "image", "决策边界（仅用前两个特征）",
        "背景颜色是模型在各个位置会给出的预测，点是真实样本。边界越曲折，模型越“记细节”；"
        "边界越平滑，模型越“看大趋势”。注意：这张图只用前两个特征重新训练，"
        "所以它的分数和上面的指标不完全一致——它用来解释“形状”，不是用来评分的。",
        {
            "image": f"data:image/png;base64,{encoded}",
            "xLabel": x_label, "yLabel": y_label,
            "extent": [round(x_min - pad_x, 4), round(x_max + pad_x, 4), round(y_min - pad_y, 4), round(y_max + pad_y, 4)],
        },
    )
