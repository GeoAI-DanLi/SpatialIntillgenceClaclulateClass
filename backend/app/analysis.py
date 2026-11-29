"""扩展输出：把 sklearn 能给出的表格、诊断图与模型内部信息补齐。

设计成"纯函数 + 数据描述"，前端按 kind 渲染，报告按 kind 重新画图。
"""
from __future__ import annotations

import base64
import io
import math
from typing import Any

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .charts import _chart, _round_list  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------- 基础工具

def _num(v: Any, nd: int = 4) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, nd)


def table(tid: str, title: str, columns: list[dict], rows: list[dict],
          note: str = "", group: str = "model", kind: str = "table") -> dict:
    return {"id": tid, "title": title, "columns": columns, "rows": rows,
            "note": note, "group": group, "kind": kind}


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white", dpi=150)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _scores_to_proba(scores) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    if s.ndim == 1:
        p = 1.0 / (1.0 + np.exp(-s))
        return np.column_stack([1 - p, p])
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- 数据概览

def dataset_overview(df: pd.DataFrame, target: str | None) -> dict:
    rows = []
    for col in list(df.columns)[:40]:
        s = df[col]
        is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        row = {
            "name": str(col),
            "type": "数值" if is_num else "类别",
            "missing": int(s.isna().sum()),
            "unique": int(s.nunique(dropna=True)),
            "mean": _num(s.mean()) if is_num else None,
            "std": _num(s.std(ddof=0)) if is_num else None,
            "min": _num(s.min()) if is_num else None,
            "max": _num(s.max()) if is_num else None,
        }
        rows.append(row)
    return table(
        "dataset_overview", "数据概览",
        [
            {"key": "name", "label": "列名"},
            {"key": "type", "label": "类型"},
            {"key": "missing", "label": "缺失", "align": "right"},
            {"key": "unique", "label": "唯一值", "align": "right"},
            {"key": "mean", "label": "均值", "align": "right"},
            {"key": "std", "label": "标准差", "align": "right"},
            {"key": "min", "label": "最小", "align": "right"},
            {"key": "max", "label": "最大", "align": "right"},
        ],
        rows,
        note="数值列给出均值/标准差/最值；类别列只看缺失与唯一值。先看量纲差异，再看缺失比例，决定要不要标准化或删列。最多展示前 40 列。",
        group="data",
    )


def correlation_chart(X: pd.DataFrame) -> dict | None:
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    if len(num) < 2:
        return None
    if len(num) > 12:
        num = sorted(num, key=lambda c: float(X[c].var(ddof=0)), reverse=True)[:12]
    corr = X[num].corr().round(3)
    return _chart(
        "correlation", "heatmap", "特征相关性",
        "每格是两个特征的皮尔逊相关系数，范围 −1 到 1。接近 ±1 说明两列几乎在说同一件事（共线），"
        "线性模型会出现系数不稳定；接近 0 说明线性上互不相关，但不代表没有非线性关系。"
        "只展示方差最大的 12 个数值特征。",
        {"x": [str(c) for c in num], "y": [str(c) for c in num],
         "matrix": [[_num(v, 3) for v in row] for row in corr.to_numpy()]},
        section="data",
    )


# ---------------------------------------------------------------- 评估表格

def cv_table(folds: list[float], label: str) -> dict:
    rows = [{"fold": f"第 {i + 1} 折", "score": _num(v)} for i, v in enumerate(folds)]
    mean = float(np.mean(folds)) if folds else None
    std = float(np.std(folds)) if folds else None
    return table(
        "cv_folds", "交叉验证逐折得分",
        [{"key": "fold", "label": "折"}, {"key": "score", "label": label, "align": "right"}],
        rows,
        note=f"均值 {_num(mean)}，标准差 {_num(std)}。标准差大说明结果依赖划分，单次测试集分数不能全信。",
        group="evaluation",
    )


def predictions_table(y_true, y_pred, proba, classes, task: str, n: int = 15) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rows = []
    if task == "classification":
        for i in range(min(n, len(y_true))):
            p = float(np.max(proba[i])) if proba is not None else None
            rows.append({
                "index": i + 1,
                "true": str(classes[int(y_true[i])]),
                "pred": str(classes[int(y_pred[i])]),
                "proba": _num(p, 3),
                "ok": "✓" if int(y_true[i]) == int(y_pred[i]) else "✗",
            })
        return table(
            "predictions", "测试集逐样本预测（前 15 条）",
            [
                {"key": "index", "label": "#", "align": "right"},
                {"key": "true", "label": "真实"},
                {"key": "pred", "label": "预测"},
                {"key": "proba", "label": "置信度", "align": "right"},
                {"key": "ok", "label": "对错", "align": "center"},
            ],
            rows,
            note="看错例长什么样：错的是边界样本、噪声标签，还是某一类被系统性判错？这比只看一个总分有用。",
            group="data",
        )
    resid = y_true - y_pred
    for i in range(min(n, len(y_true))):
        rows.append({
            "index": i + 1,
            "true": _num(y_true[i], 4),
            "pred": _num(y_pred[i], 4),
            "err": _num(resid[i], 4),
        })
    return table(
        "predictions", "测试集逐样本预测（前 15 条）",
        [
            {"key": "index", "label": "#", "align": "right"},
            {"key": "true", "label": "真实", "align": "right"},
            {"key": "pred", "label": "预测", "align": "right"},
            {"key": "err", "label": "误差", "align": "right"},
        ],
        rows,
        note="误差 = 真实 − 预测。正负号能看出系统高估还是低估；个别极端误差值得回查原始数据。",
        group="data",
    )


def coefficients_table(pipe, names: list[str]) -> dict | None:
    model = pipe.named_steps["model"]
    coef = getattr(model, "coef_", None)
    if coef is None:
        return None
    coef = np.asarray(coef, dtype=float)
    intercept = getattr(model, "intercept_", None)
    if coef.ndim == 1 or coef.shape[0] == 1:
        values = coef.reshape(-1)
        rows = [{"feature": n, "coef": _num(v)} for n, v in zip(names, values)]
        rows.sort(key=lambda r: abs(r["coef"] or 0), reverse=True)
        if intercept is not None:
            rows.append({"feature": "（截距）", "coef": _num(np.ravel(intercept)[0])})
        return table(
            "coefficients", "模型系数",
            [{"key": "feature", "label": "特征"}, {"key": "coef", "label": "系数", "align": "right"}],
            rows,
            note="正系数表示该特征越大越倾向正类/目标值越大；负系数相反。"
                 "系数大小受特征量纲影响，标准化之后才能直接比较。"
                 "树模型没有系数，用特征重要性代替。",
            group="model",
        )
    k = coef.shape[0]
    rows = []
    for i, n in enumerate(names):
        row: dict[str, Any] = {"feature": n}
        for j in range(k):
            row[f"c{j}"] = _num(coef[j, i])
        rows.append(row)
    rows.sort(key=lambda r: max(abs(r[f"c{j}"] or 0) for j in range(k)), reverse=True)
    return table(
        "coefficients", "各类别系数",
        [{"key": "feature", "label": "特征"}] +
        [{"key": f"c{j}", "label": f"类别 {j}", "align": "right"} for j in range(k)],
        rows,
        note="多分类是一对多：每个类别一组系数，比较同一特征在不同类别上的符号与大小。",
        group="model",
    )


def tree_artifacts(pipe, names: list[str], classes: list[str] | None) -> tuple[dict, dict, dict]:
    from sklearn.tree import export_text, plot_tree

    model = pipe.named_steps["model"]
    depth = int(model.get_depth())
    leaves = int(model.get_n_leaves())
    fig, ax = plt.subplots(figsize=(12, max(3.8, min(7.4, 0.34 * leaves + 1.8))))
    plot_tree(
        model, max_depth=3, feature_names=names, class_names=classes or None,
        filled=True, rounded=True, impurity=True, fontsize=8, ax=ax,
    )
    image = _png(fig)
    chart = _chart(
        "tree_structure", "image", "树结构（前 3 层）",
        "每个框是一次判断：上面是条件，左边是满足条件的样本，右边是不满足的。"
        "gini/entropy 越小说明这一格越纯；value 是各类样本数；颜色越深越纯。"
        "只画前 3 层，完整规则见下方文本。",
        {"image": image}, section="model",
    )
    text = export_text(model, feature_names=names, max_depth=3, decimals=2)
    rule_table = table(
        "tree_rules", "决策规则（前 3 层）",
        [{"key": "line", "label": "规则"}],
        [{"line": line} for line in text.splitlines()],
        note="从根节点往下读，每个缩进代表一层。规则可以直接翻译成业务语言，这是树模型最值钱的地方。",
        group="model", kind="text",
    )
    info = {"depth": depth, "leaves": leaves}
    return chart, rule_table, info


def support_table(pipe, classes: list[str]) -> dict | None:
    model = pipe.named_steps["model"]
    support = getattr(model, "n_support_", None)
    if support is None:
        return None
    rows = [{"cls": str(c), "count": int(n)} for c, n in zip(classes, np.ravel(support))]
    rows.append({"cls": "合计", "count": int(np.sum(support))})
    return table(
        "support_vectors", "支持向量",
        [{"key": "cls", "label": "类别"}, {"key": "count", "label": "支持向量数", "align": "right"}],
        rows,
        note="只有支持向量决定了分隔面：其余样本删掉重训，边界通常不变。支持向量占比高，说明数据重叠严重。",
        group="model",
    )


# ---------------------------------------------------------------- 模型内部

def model_info(pipe, spec, classes: list[str] | None) -> dict:
    outer = pipe.named_steps["model"]
    model = getattr(outer, "regressor_", outer)  # TransformedTargetRegressor → 内层网络
    info = {
        "estimator": type(model).__name__,
        "n_features_in": int(getattr(model, "n_features_in_", 0) or getattr(outer, "n_features_in_", 0) or 0),
        "params": {k: (None if v is None else v) for k, v in outer.get_params().items()
                   if isinstance(v, (int, float, str, bool)) or v is None},
        "classes": [str(c) for c in classes] if classes else [],
    }
    n_iter = getattr(model, "n_iter_", None)
    if n_iter is not None and np.size(n_iter):
        info["n_iter"] = int(np.ravel(n_iter)[0])
    hidden = getattr(model, "hidden_layer_sizes", None)
    if hidden is not None:
        try:
            info["hidden_layers"] = [int(v) for v in hidden]
        except (TypeError, ValueError):
            pass
    if hasattr(model, "n_support_"):
        info["n_support"] = int(np.sum(model.n_support_))
    if hasattr(model, "inertia_"):
        info["inertia"] = _num(model.inertia_)
    if hasattr(model, "n_components_"):
        info["n_components"] = int(model.n_components_)
    if hasattr(model, "get_depth"):
        try:
            info["depth"] = int(model.get_depth())
            info["leaves"] = int(model.get_n_leaves())
        except Exception:  # noqa: BLE001
            pass
    return info


# ---------------------------------------------------------------- 聚类

def cluster_profile_table(X: pd.DataFrame, labels) -> dict | None:
    labels = np.asarray(labels)
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])][:8]
    if not num:
        return None
    frame = X[num].copy()
    frame["__cluster"] = ["噪声" if l == -1 else f"簇{l}" for l in labels]
    grouped = frame.groupby("__cluster", sort=False)
    rows = []
    for name, g in grouped:
        row = {"cluster": name, "size": int(len(g))}
        for c in num:
            row[c] = _num(g[c].mean())
        rows.append(row)
    return table(
        "cluster_profile", "簇画像（原始特征均值）",
        [{"key": "cluster", "label": "簇"}, {"key": "size", "label": "样本数", "align": "right"}] +
        [{"key": c, "label": str(c), "align": "right"} for c in num],
        rows,
        note="把簇的均值放回业务语境：哪一簇“年龄大、消费高”，哪一簇是噪声。"
             "如果某些特征在各簇几乎一样，说明它没有参与区分。",
        group="model",
    )


def silhouette_chart(X, labels) -> dict | None:
    from sklearn.metrics import silhouette_samples

    n = len(labels)
    if n < 4 or len(set(np.asarray(labels).tolist())) < 2:
        return None
    sample = min(n, 1200)
    try:
        vals = silhouette_samples(X, labels)
    except Exception:  # noqa: BLE001
        return None
    labels = np.asarray(labels)
    scores = np.asarray(vals)
    series = []
    for c in sorted(set(labels.tolist())):
        name = "噪声" if c == -1 else f"簇{c}"
        pts = [[int(i), _num(scores[i], 4)] for i in range(len(scores)) if labels[i] == c]
        series.append({"name": name, "points": pts})
    return _chart(
        "silhouette_samples", "silhouette", "逐样本轮廓系数",
        "每个点是样本的轮廓系数：越接近 1 越“属于自己簇”，负值说明它更像别的簇。"
        "柱子整体在 0 以上、各簇厚度均匀，说明划分健康；出现长尾负值，说明簇边界有重叠。",
        {"series": series, "mean": _num(np.mean(scores)), "sample": sample},
        section="advanced",
    )


def dendrogram_chart(X, method: str) -> dict | None:
    try:
        from scipy.cluster.hierarchy import dendrogram, linkage

        if len(X) > 800:
            return None
        Z = linkage(np.asarray(X), method=method if method != "ward" else "ward")
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        dendrogram(Z, ax=ax, no_labels=True, color_threshold=0)
        ax.set_ylabel("合并距离")
        ax.set_xlabel("样本（叶节点）")
        ax.set_title("层次聚类树状图")
        img = _png(fig)
    except Exception:  # noqa: BLE001
        return None
    return _chart(
        "dendrogram", "image", "树状图（dendrogram）",
        "每个叶节点是一个样本，两条线合并的高度表示“这两簇有多不相似”。"
        "在很高的位置才合并，说明它们本来就很不同；在很低的位置合并，说明样本很接近。"
        "在某个高度横切一刀，就得到对应数量的簇。",
        {"image": img},
        section="model",
    )


def kdistance_chart(X, min_samples: int, eps: float) -> dict | None:
    try:
        from sklearn.neighbors import NearestNeighbors

        n = len(X)
        k = max(2, min(int(min_samples), n - 1))
        nn = NearestNeighbors(n_neighbors=k).fit(X)
        dist, _ = nn.kneighbors(X)
        d = np.sort(dist[:, -1])
    except Exception:  # noqa: BLE001
        return None
    return _chart(
        "kdistance", "kdistance", "k-距离图：怎么选 eps",
        "把每个点到第 k 个邻居的距离从小到大排序。曲线拐弯的地方通常就是合适的 eps："
        "拐点之前是簇内距离，拐点之后开始出现跨簇的远距离。"
        "当前 eps 显示为水平线，匹配拐点说明密度阈值合理。",
        {"x": list(range(1, len(d) + 1)), "y": _round_list(d, 4), "eps": _num(eps, 4)},
        section="advanced",
    )


# ---------------------------------------------------------------- 降维

def pca_artifacts(model, feature_names: list[str]) -> tuple[dict | None, dict | None]:
    comps = getattr(model, "components_", None)
    if comps is None:
        return None, None
    comps = np.asarray(comps, dtype=float)
    n_comp = min(comps.shape[0], 3)
    order = np.argsort(np.abs(comps[:n_comp]).max(axis=0))[::-1][:12]
    names = [feature_names[i] for i in order]
    matrix = [[_num(comps[k, i], 3) for i in order] for k in range(n_comp)]
    chart = _chart(
        "pca_loadings", "heatmap", "主成分载荷",
        "每行是一个主成分，每列是一个原始特征，数值是“这个特征在该方向上的权重”。"
        "正负号表示方向：正权重越大，该特征值越大越会把样本推向这个方向。"
        "同一主成分里权重都差不多，说明它混合了多个特征，解释时要谨慎。",
        {"x": names, "y": [f"PC{k + 1}" for k in range(n_comp)], "matrix": matrix},
        section="model",
    )
    rows = []
    for k in range(n_comp):
        row = {"pc": f"PC{k + 1}"}
        for i, name in zip(order, names):
            row[name] = _num(comps[k, i], 3)
        rows.append(row)
    tbl = table(
        "pca_loadings_table", "载荷表（绝对值最大的特征）",
        [{"key": "pc", "label": "主成分"}] +
        [{"key": n, "label": n, "align": "right"} for n in names],
        rows,
        note="用这张表给主成分起名字：权重最大的几个特征，往往能概括这个方向的含义。",
        group="model",
    )
    return chart, tbl


# ---------------------------------------------------------------- 部分依赖

def pdp_chart(pipe, X: pd.DataFrame, feature: str, task: str,
              classes: list[str] | None, grid: int = 25) -> dict | None:
    if feature not in X.columns or not pd.api.types.is_numeric_dtype(X[feature]):
        return None
    lo, hi = X[feature].quantile(0.05), X[feature].quantile(0.95)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        return None
    values = np.linspace(float(lo), float(hi), grid)
    sample = X.sample(n=min(150, len(X)), random_state=0).copy()
    series: list[dict] = []
    try:
        if task == "regression":
            ys = []
            for v in values:
                s = sample.copy()
                s[feature] = v
                ys.append(float(np.mean(pipe.predict(s))))
            series.append({"name": "平均预测值", "values": _round_list(ys)})
            ylabel = "平均预测值"
        else:
            if hasattr(pipe, "predict_proba"):
                proba = [np.mean(pipe.predict_proba(_with(sample, feature, v)), axis=0) for v in values]
            else:
                proba = [_scores_to_proba(pipe.decision_function(_with(sample, feature, v))).mean(axis=0)
                         for v in values]
            arr = np.vstack(proba)
            names = classes or [f"类别{i}" for i in range(arr.shape[1])]
            for j, name in enumerate(names):
                series.append({"name": str(name), "values": _round_list(arr[:, j])})
            ylabel = "平均预测概率"
    except Exception:  # noqa: BLE001
        return None
    import re

    pid = "pdp_" + re.sub(r"[^0-9A-Za-z\u4e00-\u9fa5]+", "_", str(feature))
    return _chart(
        pid, "line", f"部分依赖：{feature}",
        "固定其他特征不动，只把这个特征从 5% 分位调到 95% 分位，看预测平均怎么变。"
        "曲线平 → 模型几乎不看它；单调上升/下降 → 方向明确；出现台阶或拐点 → 树模型学到的阈值；"
        "出现 U 形 → 非线性关系。注意：相关特征之间会互相“分摊”影响，PD 不是因果。",
        {"x": _round_list(values), "xLabel": feature, "yLabel": ylabel,
         "series": series, "yMin": 0 if task != "regression" else None,
         "xFormat": "float", "xInterval": 2},
        section="advanced",
    )


def _with(df: pd.DataFrame, col: str, value: float) -> pd.DataFrame:
    s = df.copy()
    s[col] = value
    return s


# ---------------------------------------------------------------- 验证曲线

VALIDATION_PARAMS: dict[str, tuple[str, list[Any]]] = {
    "knn": ("n_neighbors", [1, 3, 5, 9, 15, 25]),
    "logistic": ("C", [0.01, 0.1, 1, 10]),
    "decision_tree": ("max_depth", [1, 2, 3, 4, 6, 8, 12]),
    "svm": ("C", [0.1, 1, 10, 100]),
    "naive_bayes": ("var_smoothing", [1e-9, 1e-7, 1e-5, 1e-3]),
    "mlp": ("alpha", [1e-5, 1e-4, 1e-3, 1e-2]),
    "mlp_reg": ("alpha", [1e-5, 1e-4, 1e-3, 1e-2]),
    "ridge": ("alpha", [0.01, 0.1, 1, 10, 100]),
    "lasso": ("alpha", [0.001, 0.01, 0.1, 1]),
    "tree_reg": ("max_depth", [1, 2, 3, 4, 6, 8, 12]),
    "random_forest": ("max_depth", [3, 6, 10]),
    "forest_reg": ("max_depth", [3, 6, 10]),
}


def validation_chart(spec, params: dict, X: pd.DataFrame, y, task: str,
                     scaling: str, missing: str, seed: int) -> dict | None:
    from sklearn.model_selection import cross_validate

    cfg = VALIDATION_PARAMS.get(spec.id)
    if not cfg:
        return None
    key, values = cfg
    if len(X) > 1500:
        return None
    scoring = "accuracy" if task == "classification" else "r2"
    train_scores, test_scores, used = [], [], []
    try:
        from sklearn.base import clone

        from . import prep

        for v in values:
            p = dict(params)
            p[key] = v
            est = spec.builder(p)
            pipe = prep.build_pipeline(est, X, scaling, missing)
            cv = 3 if len(X) <= 600 else 2
            res = cross_validate(pipe, X, y, cv=cv, scoring=scoring,
                                 return_train_score=True, n_jobs=1)
            used.append(v)
            train_scores.append(float(np.mean(res["train_score"])))
            test_scores.append(float(np.mean(res["test_score"])))
    except Exception:  # noqa: BLE001
        return None
    return _chart(
        "validation_curve", "line", f"验证曲线：{key}",
        "横轴是参数取值，纵轴是交叉验证得分。训练线高、验证线低且差距大 → 过拟合区；"
        "两条线都低且靠近 → 欠拟合区；验证线在某处达到峰值后下降，那个位置通常是较好的取值。"
        f"这次扫描的是 {key}，共 {len(used)} 个取值。",
        {"x": used, "xLabel": key, "yLabel": "准确率" if task == "classification" else "R²",
         "series": [
             {"name": "训练集", "values": _round_list(train_scores)},
             {"name": "验证集", "values": _round_list(test_scores)},
         ],
         "yMin": 0, "yMax": 1.05 if task == "classification" else None},
        section="advanced",
    )


# ---------------------------------------------------------------- 概率诊断（二分类）

def calibration_chart(y_true, proba) -> dict | None:
    from sklearn.calibration import calibration_curve

    if proba is None or proba.shape[1] != 2:
        return None
    try:
        frac, mean_pred = calibration_curve(y_true, proba[:, 1], n_bins=8, strategy="quantile")
    except ValueError:
        return None
    from sklearn.metrics import brier_score_loss

    brier = _num(brier_score_loss(y_true, proba[:, 1]))
    return _chart(
        "calibration", "calibration", "概率校准曲线",
        "横轴是模型说“正类概率”，纵轴是实际正类比例。贴着对角线说明概率可信："
        "模型说 0.8，就真的约有 80% 是正类。曲线在对角线下方 → 过度自信；上方 → 过度保守。"
        f"Brier 分数 {brier}（越小越好，0 是完美）。",
        {"x": _round_list(mean_pred), "y": _round_list(frac), "brier": brier},
        section="advanced",
    )


def lift_chart(y_true, proba) -> dict | None:
    if proba is None or proba.shape[1] != 2:
        return None
    y = np.asarray(y_true)
    p = np.asarray(proba)[:, 1]
    order = np.argsort(-p)
    y_sorted = y[order]
    cum = np.cumsum(y_sorted) / max(1, y_sorted.sum())
    x = np.arange(1, len(y_sorted) + 1) / len(y_sorted)
    base = y_sorted.mean()
    return _chart(
        "lift", "lift", "累积增益 / Lift",
        "把样本按“预测为正类的概率”从高到低排序，横轴是检查的比例，纵轴是抓到的正例比例。"
        "曲线越早升到 1，说明模型越能把正例排在前面。对角线是随机排序的基线。"
        "适合讲“只查前 20% 能抓到多少”的真实业务问题。",
        {"x": _round_list(x), "y": _round_list(cum), "base": _num(base)},
        section="advanced",
    )


def threshold_chart(y_true, proba) -> dict | None:
    from sklearn.metrics import precision_recall_curve

    if proba is None or proba.shape[1] != 2:
        return None
    try:
        prec, rec, thr = precision_recall_curve(y_true, proba[:, 1])
    except ValueError:
        return None
    idx = np.linspace(0, len(thr) - 1, min(80, len(thr))).astype(int)
    return _chart(
        "threshold", "threshold", "阈值与精确率/召回率",
        "默认阈值 0.5 不一定最优。横轴是判定阈值：阈值调高 → 更保守，精确率升、召回率降；"
        "阈值调低 → 抓得更全，误报也更多。选哪个取决于业务：筛查要高召回，确诊要高精确。",
        {"thresholds": _round_list(thr[idx], 3), "precision": _round_list(prec[idx]),
         "recall": _round_list(rec[idx])},
        section="advanced",
    )


def proba_hist_chart(y_true, proba) -> dict | None:
    if proba is None or proba.shape[1] != 2:
        return None
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba)[:, 1]
    bins = np.linspace(0, 1, 11)
    neg, _ = np.histogram(p[y == 0], bins=bins)
    pos, _ = np.histogram(p[y == 1], bins=bins)
    centers = (bins[:-1] + bins[1:]) / 2
    return _chart(
        "proba_hist", "hist2", "预测概率分布",
        "按真实类别分别统计模型给出的正类概率。两类分得越开，模型越有把握；"
        "大量样本堆在 0.5 附近，说明模型“犹豫”，此时单看准确率会掩盖不确定性。",
        {"bins": _round_list(centers, 2), "neg": [int(v) for v in neg], "pos": [int(v) for v in pos],
         "labels": ["真实负类", "真实正类"]},
        section="advanced",
    )


# ---------------------------------------------------------------- 回归诊断

def qq_chart(residuals) -> dict | None:
    from scipy import stats

    r = np.asarray(residuals, dtype=float)
    if len(r) < 8:
        return None
    r = np.sort(r)
    theo = stats.norm.ppf((np.arange(1, len(r) + 1) - 0.5) / len(r))
    return _chart(
        "qq", "scatter", "残差 Q-Q 图",
        "横轴是正态分布的理论分位数，纵轴是残差的实际分位数。点贴着对角线说明残差近似正态，"
        "线性回归的置信区间才可靠。两端偏离 → 厚尾/异常值；呈弧形 → 残差有偏态，考虑对目标做变换。",
        {"series": [{"name": "残差", "points": [[_num(a, 3), _num(b, 3)] for a, b in zip(theo, r)]}],
         "xLabel": "理论分位数", "yLabel": "残差分位数",
         "diagonal": [[float(theo.min()), float(theo.min())], [float(theo.max()), float(theo.max())]]},
        section="advanced",
    )
