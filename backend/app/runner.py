"""训练编排：预处理 → 划分 → 拟合 → 指标 → 图表 → 解释 → 落盘。"""
from __future__ import annotations

import math
import time
import uuid
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, learning_curve
from sklearn.pipeline import Pipeline

from . import analysis, charts, data, explain, metrics, prep, storage
from .config import LEARNING_CURVE_MAX_ROWS
from .registry import AlgorithmSpec, get_algorithm, resolve_params
from .session import runs_dir

CORE_SECTIONS = {
    "class_distribution": "data",
    "confusion": "core",
    "roc": "core",
    "pr": "core",
    "importance": "core",
    "learning_curve": "core",
    "boundary": "core",
    "pred_vs_true": "core",
    "residual_hist": "core",
    "residual_scatter": "core",
    "cluster_scatter": "core",
    "elbow": "advanced",
    "projection": "core",
    "pca_variance": "core",
    "pca_cumulative": "core",
}


class RunError(ValueError):
    pass


def _now() -> str:
    return pd.Timestamp.now().isoformat(timespec="seconds")


def _safe_float(v):
    try:
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return None


def _cv_splitter(task: str, y, requested: int, seed: int):
    if task == "classification":
        counts = np.bincount(np.asarray(y, dtype=int))
        k = int(max(2, min(requested, counts.min())))
        return StratifiedKFold(n_splits=k, shuffle=True, random_state=seed), k
    k = int(max(2, min(requested, max(2, len(y) // 2))))
    return KFold(n_splits=k, shuffle=True, random_state=seed), k


def _scores_to_proba(scores) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    if s.ndim == 1:
        p = 1.0 / (1.0 + np.exp(-s))
        return np.column_stack([1 - p, p])
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)


def _proba_or_scores(pipe, X, spec) -> tuple[np.ndarray | None, bool]:
    if not spec.proba:
        return None, False
    try:
        if hasattr(pipe, "predict_proba"):
            return pipe.predict_proba(X), True
        if hasattr(pipe, "decision_function"):
            return _scores_to_proba(pipe.decision_function(X)), False
    except Exception:  # noqa: BLE001
        return None, False
    return None, False


def _importance(pipe: Pipeline, spec: AlgorithmSpec, X_fit: pd.DataFrame, y_fit,
                X_test: pd.DataFrame, y_test, task: str, names_hint: list[str]):
    """返回 (名单, 方法, 标准差列表)。标准差只对置换重要性有意义。"""
    model = pipe.named_steps["model"]
    names = prep.feature_names_out(pipe, names_hint)
    try:
        if spec.importance == "coef":
            coef = np.asarray(model.coef_, dtype=float)
            if coef.ndim == 1:
                values = coef
            elif coef.shape[0] == 1:
                values = coef[0]
            else:
                values = np.abs(coef).mean(axis=0)
            return list(zip(names, [float(v) for v in values])), "coef", None
        if spec.importance == "impurity":
            values = np.asarray(model.feature_importances_, dtype=float)
            return list(zip(names, [float(v) for v in values])), "impurity", None
        if spec.importance == "permutation":
            scoring = "accuracy" if task == "classification" else "r2"
            n = min(len(X_test), 1500)
            r = permutation_importance(
                pipe, X_test.iloc[:n], y_test[:n], scoring=scoring,
                n_repeats=5, random_state=42, n_jobs=1,
            )
            names = [str(c) for c in X_test.columns]
            return (list(zip(names, [float(v) for v in r.importances_mean])), "permutation",
                    [float(v) for v in r.importances_std])
    except Exception:  # noqa: BLE001
        return [], None, None
    return [], None, None


def _metric_cards(task: str, m: dict, cv_mean, cv_std) -> tuple[dict, list[dict]]:
    if task == "classification":
        primary = {"key": "accuracy", "label": "测试集准确率", "value": m.get("accuracy"), "format": "percent"}
        cards = [
            {"key": "accuracy", "label": "测试集准确率", "value": m.get("accuracy"), "format": "percent",
             "hint": f"全猜多数类的基线是 {m.get('baseline_accuracy', 0) * 100:.1f}%"},
            {"key": "f1_macro", "label": "宏平均 F1", "value": m.get("f1_macro"), "format": "number",
             "hint": "每类同等权重，不平衡时更诚实"},
            {"key": "balanced_accuracy", "label": "平衡准确率", "value": m.get("balanced_accuracy"), "format": "percent",
             "hint": "先按类算召回再平均"},
            {"key": "roc_auc", "label": "ROC AUC", "value": m.get("roc_auc"), "format": "number",
             "hint": "0.5 = 瞎猜，1.0 = 完美"},
            {"key": "cohen_kappa", "label": "Cohen's κ", "value": m.get("cohen_kappa"), "format": "number",
             "hint": "扣除“碰巧猜对”后的一致性"},
            {"key": "mcc", "label": "MCC", "value": m.get("mcc"), "format": "number",
             "hint": "不平衡时比 F1 更稳，−1~1"},
            {"key": "brier", "label": "Brier", "value": m.get("brier"), "format": "number",
             "hint": "概率误差，越小越好（二分类）"},
            {"key": "top_k", "label": "Top-3 准确率", "value": (m.get("top_k") or {}).get("value"),
             "format": "percent", "hint": "前 3 个候选里命中（多分类）"},
            {"key": "train_score", "label": "训练集准确率", "value": m.get("train_score"), "format": "percent",
             "hint": "和测试集差距越大越过拟合"},
            {"key": "cv", "label": "交叉验证", "value": cv_mean, "format": "percent",
             "hint": f"± {cv_std * 100:.1f}%" if cv_std is not None else ""},
        ]
        return primary, cards
    if task == "regression":
        primary = {"key": "r2", "label": "测试集 R²", "value": m.get("r2"), "format": "number"}
        cards = [
            {"key": "r2", "label": "测试集 R²", "value": m.get("r2"), "format": "number", "hint": "1 完美，0 = 猜均值"},
            {"key": "mae", "label": "MAE", "value": m.get("mae"), "format": "number", "hint": "平均绝对误差"},
            {"key": "rmse", "label": "RMSE", "value": m.get("rmse"), "format": "number", "hint": "对大误差更敏感"},
            {"key": "medae", "label": "MedAE", "value": m.get("medae"), "format": "number", "hint": "中位绝对误差，抗异常值"},
            {"key": "max_error", "label": "最大误差", "value": m.get("max_error"), "format": "number",
             "hint": "最坏的那个样本错得多离谱"},
            {"key": "train_score", "label": "训练集 R²", "value": m.get("train_score"), "format": "number",
             "hint": "和测试集差距越大越过拟合"},
            {"key": "cv", "label": "交叉验证 R²", "value": cv_mean, "format": "number",
             "hint": f"± {cv_std:.3f}" if cv_std is not None else ""},
            {"key": "mape", "label": "MAPE", "value": m.get("mape"), "format": "percent", "hint": "平均相对误差"},
        ]
        return primary, cards
    if task == "clustering":
        primary = {"key": "silhouette", "label": "轮廓系数", "value": m.get("silhouette"), "format": "number"}
        cards = [
            {"key": "silhouette", "label": "轮廓系数", "value": m.get("silhouette"), "format": "number",
             "hint": ">0.5 清晰，<0.25 模糊"},
            {"key": "n_clusters", "label": "簇数", "value": m.get("n_clusters"), "format": "int"},
            {"key": "davies_bouldin", "label": "Davies-Bouldin", "value": m.get("davies_bouldin"), "format": "number",
             "hint": "越小越好"},
            {"key": "calinski_harabasz", "label": "Calinski-Harabasz", "value": m.get("calinski_harabasz"),
             "format": "number", "hint": "越大越好"},
            {"key": "inertia", "label": "簇内平方和", "value": m.get("inertia"), "format": "number",
             "hint": "K-Means 才有，越小越紧"},
            {"key": "noise_ratio", "label": "噪声比例", "value": m.get("noise_ratio"), "format": "percent",
             "hint": "仅 DBSCAN 有意义"},
            {"key": "n_samples", "label": "样本数", "value": m.get("n_samples"), "format": "int"},
        ]
        return primary, cards
    primary = {"key": "total_explained", "label": "累计解释方差", "value": m.get("total_explained"), "format": "percent"}
    cards = [
        {"key": "total_explained", "label": "累计解释方差", "value": m.get("total_explained"), "format": "percent"},
        {"key": "n_components", "label": "输出维度", "value": m.get("n_components"), "format": "int"},
        {"key": "reconstruction_mse", "label": "重构误差", "value": m.get("reconstruction_mse"), "format": "number",
         "hint": "压回原空间后差多少（PCA）"},
        {"key": "trustworthiness", "label": "邻居保持度", "value": m.get("trustworthiness"), "format": "number",
         "hint": "仅 t-SNE"},
        {"key": "kl_divergence", "label": "KL 散度", "value": m.get("kl_divergence"), "format": "number",
         "hint": "仅 t-SNE，越小越好"},
    ]
    return primary, cards


def _score_bucket(value: float | None) -> str | None:
    if value is None:
        return None
    pct = max(0.0, min(100.0, float(value) * 100))
    edges = [("<50", 0), ("50-60", 50), ("60-70", 60), ("70-80", 70), ("80-90", 80), ("90-100", 90)]
    label = "<50"
    for name, lo in edges:
        if pct >= lo:
            label = name
    return label


def _prediction_review(pred: dict | None, m: dict, task: str) -> dict | None:
    if not pred:
        return None
    score = m.get("accuracy") if task == "classification" else m.get("r2")
    train = m.get("train_score")
    gap = (train - score) if (train is not None and score is not None) else None
    threshold = 0.10 if task == "classification" else 0.15
    overfit = bool(gap is not None and gap > threshold)
    given_overfit = pred.get("overfit")
    return {
        "given_bucket": pred.get("bucket"),
        "actual_bucket": _score_bucket(score),
        "bucket_hit": pred.get("bucket") == _score_bucket(score) if pred.get("bucket") else None,
        "given_overfit": given_overfit,
        "actual_overfit": overfit,
        "overfit_hit": (given_overfit == ("yes" if overfit else "no")) if given_overfit else None,
        "confidence": pred.get("confidence", 3),
        "note": pred.get("note", ""),
        "actual_score": score,
        "gap": gap,
    }


def _plot_sample(values, labels, limit: int = 4000, seed: int = 42):
    """二维散点最多画 4000 个点；大样本只影响观感，不影响指标。"""
    n = len(values)
    if n <= limit:
        return values, labels
    rng = np.random.RandomState(seed)
    idx = rng.choice(n, size=limit, replace=False)
    idx.sort()
    sampled = values[idx] if hasattr(values, "__getitem__") else [values[i] for i in idx]
    return sampled, [labels[i] for i in idx]


def _check_target(df: pd.DataFrame, target: str | None, task: str) -> None:
    """在训练前拦截“任务类型与目标列不匹配”，给出可执行的建议。"""
    if task not in ("classification", "regression"):
        return
    if not target:
        raise RunError("请选择目标列。")
    if target not in df.columns:
        raise RunError(f"目标列「{target}」不在数据里。")
    s = df[target].dropna()
    if s.empty:
        raise RunError(f"目标列「{target}」全是缺失值，无法训练。")
    numeric = pd.api.types.is_numeric_dtype(s)
    unique = int(s.nunique())
    n = max(int(len(s)), 1)

    if task == "classification":
        if unique < 2:
            raise RunError(f"目标列「{target}」只有一个取值，无法做分类。")
        if numeric:
            values = pd.to_numeric(s, errors="coerce")
            integral = bool(np.all(np.isclose(values, np.round(values))))
            looks_continuous = (not integral) or unique > 50 or (unique > 20 and unique / n > 0.2)
            if looks_continuous:
                raise RunError(
                    f"目标列「{target}」是连续数值（{unique} 个不同取值，范围 "
                    f"{values.min():.3g}–{values.max():.3g}），不能直接做分类。"
                    "分类要求目标是离散类别，例如 0/1、是/否、品种名。"
                    "如果这是回归问题，请回到第二步选择「回归」，再选线性回归、岭回归、决策树回归或随机森林回归；"
                    "如果确实想分类，需要先把目标列分箱成“低/中/高”这类离散标签。"
                )
        elif unique > 50:
            raise RunError(
                f"目标列「{target}」有 {unique} 个不同类别，类别太多，不适合做分类。"
                "请确认是否选错了目标列。"
            )
    else:  # regression
        if not numeric:
            raise RunError(
                f"目标列「{target}」是类别型（{unique} 个类别），不能做回归。"
                "回归要求目标是连续数值，例如价格、分数、进展指标；"
                "如果这是分类问题，请回到第二步选择「分类」。"
            )
        if unique < 2:
            raise RunError(f"目标列「{target}」只有一个取值，无法做回归。")


def run_experiment(
    dataset_id: str,
    algorithm_id: str,
    target: str | None,
    features: list[str] | None,
    params_in: dict[str, Any],
    cfg,
    prediction: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    df = data.load_dataset_frame(dataset_id)
    meta = data.load_dataset_meta(dataset_id)
    spec = get_algorithm(algorithm_id)
    params = resolve_params(spec, params_in)
    task = spec.task

    if task in ("classification", "regression") and not target:
        raise RunError("请选择目标列。")
    if task in ("clustering", "reduction"):
        features = [c for c in (features or list(df.columns)) if c != target]
    else:
        _check_target(df, target, task)

    prepared = prep.prepare_xy(df, target, features, task)
    X = prepared.X
    y = prepared.y

    if cfg.missing == "drop":
        if task in ("classification", "regression"):
            subset = X.notna().all(axis=1)
            X = X[subset]
            y = y[np.asarray(subset)]
        else:
            X = X.dropna(axis=0)

    if len(X) < 12:
        raise RunError("有效样本不足 12 条，无法稳定训练。")

    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    X = prep._cap_categories(X, cat_cols)
    constant_features = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
    high_cardinality = [c for c in cat_cols if X[c].nunique(dropna=True) > 30]
    n_features = len(X.columns)

    if task in ("classification", "regression"):
        from sklearn.model_selection import train_test_split

        strat = y if task == "classification" else None
        if strat is not None:
            counts = np.bincount(np.asarray(strat, dtype=int))
            if counts.min() < 2 or counts.min() * cfg.test_size < 1:
                strat = None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=cfg.test_size, random_state=cfg.seed, stratify=strat
        )
    else:
        X_train = X_test = X
        y_train = y_test = None

    estimator = spec.builder(params)
    pipe = prep.build_pipeline(estimator, X_train, cfg.scaling, cfg.missing)

    fit_start = time.perf_counter()
    cv_mean = cv_std = None
    cv_k = cfg.cv
    cv_folds: list[float] = []
    importance: list[tuple[str, float]] = []
    importance_std: list[float] | None = None
    importance_method = None
    proba = None
    proba_real = False
    labels = None
    Xt = None
    embedding = None

    if task == "classification":
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_pred_train = pipe.predict(X_train)
        proba, proba_real = _proba_or_scores(pipe, X_test, spec)
        m = metrics.classification_metrics(
            y_test, y_pred, proba, prepared.classes, y_train, y_pred_train,
            proba_is_real=proba_real,
        )
        splitter, cv_k = _cv_splitter(task, y_train, cfg.cv, cfg.seed)
        try:
            res = cross_validate(pipe, X_train, y_train, cv=splitter, scoring="accuracy", n_jobs=1)
            cv_folds = [float(v) for v in res["test_score"]]
            cv_mean, cv_std = float(np.mean(cv_folds)), float(np.std(cv_folds))
        except Exception:  # noqa: BLE001
            pass
    elif task == "regression":
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_pred_train = pipe.predict(X_train)
        proba = None
        m = metrics.regression_metrics(y_test, y_pred, y_train, y_pred_train)
        splitter, cv_k = _cv_splitter(task, y_train, cfg.cv, cfg.seed)
        try:
            res = cross_validate(pipe, X_train, y_train, cv=splitter, scoring="r2", n_jobs=1)
            cv_folds = [float(v) for v in res["test_score"]]
            cv_mean, cv_std = float(np.mean(cv_folds)), float(np.std(cv_folds))
        except Exception:  # noqa: BLE001
            pass
    elif task == "clustering":
        pipe.fit(X_train)
        model = pipe.named_steps["model"]
        labels = getattr(model, "labels_", None)
        if labels is None:
            labels = pipe.predict(X_train)
        labels = np.asarray(labels)
        Xt = pipe[:-1].transform(X_train)
        m = metrics.clustering_metrics(Xt, labels)
        m["inertia"] = _safe_float(getattr(model, "inertia_", None))
    else:
        embedding = pipe.fit_transform(X_train)
        model = pipe.named_steps["model"]
        Xt = pipe[:-1].transform(X_train)
        m = metrics.reduction_metrics(model, Xt)

    fit_ms = (time.perf_counter() - fit_start) * 1000

    # ------------------------------------------------------------ 核心图表
    chart_list: list[dict] = []
    tables: list[dict] = [analysis.dataset_overview(df, target)]
    labels_out: list[str] | None = None

    if task == "classification":
        labels_out = [str(c) for c in prepared.classes]
        chart_list.append(charts.class_distribution_chart(
            labels_out, [int(v) for v in m["class_support"]]
        ))
        chart_list.append(charts.confusion_chart(m["confusion"], labels_out))
        if proba is not None:
            roc = charts.roc_chart(y_test, proba, labels_out)
            if roc:
                chart_list.append(roc)
            pr = charts.pr_chart(y_test, proba, labels_out)
            if pr:
                chart_list.append(pr)
        importance, importance_method, importance_std = _importance(
            pipe, spec, X_train, y_train, X_test, y_test, task, [str(c) for c in X_train.columns]
        )
        if importance:
            chart_list.append(charts.importance_chart(
                [n for n, _ in importance], [v for _, v in importance], importance_method or "impurity"
            ))
        lc = _learning_curve(pipe, X_train, y_train, "accuracy", "准确率", cfg.seed)
        if lc:
            chart_list.append(lc)
        if spec.boundary:
            bd = _boundary(pipe, spec, params, X, y, prepared.classes)
            if bd:
                chart_list.append(bd)
    elif task == "regression":
        chart_list.append(charts.regression_scatter_chart(y_test, y_pred))
        chart_list.extend(charts.residual_chart(y_test, y_pred))
        importance, importance_method, importance_std = _importance(
            pipe, spec, X_train, y_train, X_test, y_test, task, [str(c) for c in X_train.columns]
        )
        if importance:
            chart_list.append(charts.importance_chart(
                [n for n, _ in importance], [v for _, v in importance], importance_method or "impurity"
            ))
        lc = _learning_curve(pipe, X_train, y_train, "r2", "R²", cfg.seed)
        if lc:
            chart_list.append(lc)
    elif task == "clustering":
        Xt_full = pipe[:-1].transform(X)
        emb = PCA(n_components=2, random_state=42).fit_transform(Xt_full)
        cluster_names = [("噪声" if l == -1 else f"簇{l}") for l in labels]
        centers = None
        model = pipe.named_steps["model"]
        if hasattr(model, "cluster_centers_"):
            try:
                centers = PCA(n_components=2, random_state=42).fit(Xt_full).transform(model.cluster_centers_)
            except Exception:  # noqa: BLE001
                centers = None
        chart_list.append(charts.cluster_scatter_chart(
            charts.scatter_series(*_plot_sample(emb, cluster_names), centers=centers,
                                  x_label="主成分 1", y_label="主成分 2")
        ))
        if spec.id == "kmeans" and len(X) <= 2000:
            elbow = _elbow(X_train, cfg)
            if elbow:
                chart_list.append(elbow)
    else:
        emb = np.asarray(embedding)
        if target and target in df.columns and len(df) == len(emb):
            raw = df[target].astype(str).tolist()
        else:
            raw = ["样本"] * len(emb)
        xl = "PC1" if spec.id == "pca" else "t-SNE 1"
        yl = "PC2" if spec.id == "pca" else "t-SNE 2"
        emb_plot, raw_plot = _plot_sample(emb, raw)
        chart_list.append(charts.projection_scatter_chart(emb_plot.tolist(), raw_plot, xl, yl))
        if spec.id == "pca" and m.get("explained_variance"):
            chart_list.extend(charts.pca_variance_chart(m["explained_variance"], m["cumulative"]))

    for c in chart_list:
        c.setdefault("section", CORE_SECTIONS.get(c["id"], "core"))

    # ------------------------------------------------------------ 扩展图表与表格
    extra_charts: list[dict] = []
    scoring_label = "准确率" if task == "classification" else "R²"

    if task in ("classification", "regression"):
        if cv_folds:
            tables.append(analysis.cv_table(cv_folds, scoring_label))
        tables.append(analysis.predictions_table(
            y_test, y_pred, proba if task == "classification" else None,
            labels_out, task,
        ))
    if task == "classification":
        tables.append(_per_class_table(m["per_class"]))
        if importance:
            tables.append(_importance_table(importance, importance_std, importance_method))
        coef = analysis.coefficients_table(pipe, prep.feature_names_out(pipe, [str(c) for c in X_train.columns]))
        if coef:
            tables.append(coef)
        if spec.id in ("decision_tree", "tree_reg"):
            chart, rules, _info = analysis.tree_artifacts(
                pipe, prep.feature_names_out(pipe, [str(c) for c in X_train.columns]), labels_out
            )
            extra_charts.append(chart)
            tables.append(rules)
        if spec.id == "svm":
            sup = analysis.support_table(pipe, labels_out)
            if sup:
                tables.append(sup)
        if proba is not None and len(labels_out) == 2:
            if proba_real:
                cal = analysis.calibration_chart(y_test, proba)
                if cal:
                    extra_charts.append(cal)
            for fn in (analysis.lift_chart, analysis.threshold_chart, analysis.proba_hist_chart):
                c = fn(y_test, proba)
                if c:
                    extra_charts.append(c)
        pdp = _pdp_charts(pipe, X_train, task, labels_out, importance)
        extra_charts.extend(pdp)
    elif task == "regression":
        coef = analysis.coefficients_table(pipe, prep.feature_names_out(pipe, [str(c) for c in X_train.columns]))
        if coef:
            tables.append(coef)
        if importance:
            tables.append(_importance_table(importance, importance_std, importance_method))
        if spec.id == "tree_reg":
            chart, rules, _info = analysis.tree_artifacts(
                pipe, prep.feature_names_out(pipe, [str(c) for c in X_train.columns]), None
            )
            extra_charts.append(chart)
            tables.append(rules)
        qq = analysis.qq_chart(np.asarray(y_test) - np.asarray(y_pred))
        if qq:
            extra_charts.append(qq)
        extra_charts.extend(_pdp_charts(pipe, X_train, task, None, importance))
    elif task == "clustering":
        profile = analysis.cluster_profile_table(X, labels)
        if profile:
            tables.append(profile)
        sil = analysis.silhouette_chart(Xt_full, labels)
        if sil:
            extra_charts.append(sil)
        if spec.id == "agglomerative":
            dendro = analysis.dendrogram_chart(Xt_full, params.get("linkage", "ward"))
            if dendro:
                extra_charts.append(dendro)
        if spec.id == "dbscan":
            kd = analysis.kdistance_chart(Xt_full, int(params.get("min_samples", 5)), float(params.get("eps", 0.5)))
            if kd:
                extra_charts.append(kd)
    else:
        if spec.id == "pca":
            load_chart, load_table = analysis.pca_artifacts(pipe.named_steps["model"],
                                                            [str(c) for c in X_train.columns])
            if load_chart:
                extra_charts.append(load_chart)
            if load_table:
                tables.append(load_table)

    corr = analysis.correlation_chart(X)
    if corr:
        extra_charts.append(corr)

    if task in ("classification", "regression") and spec.id in analysis.VALIDATION_PARAMS:
        vc = analysis.validation_chart(
            spec, params, X_train, y_train, task, cfg.scaling, cfg.missing, cfg.seed
        )
        if vc:
            extra_charts.append(vc)

    chart_list.extend(extra_charts)

    # ------------------------------------------------------------ 解释
    model_info = analysis.model_info(pipe, spec, labels_out)
    ctx = {
        "task": task,
        "spec": spec,
        "algorithm_name": spec.name,
        "dataset_name": meta.get("name", "数据集"),
        "params": params,
        "metrics": m,
        "classes": labels_out,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_samples": int(len(X)),
        "n_features": n_features,
        "cv": cv_k,
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "importance": importance,
        "constant_features": constant_features,
        "high_cardinality": high_cardinality,
        "target": target,
        "features": [str(c) for c in X.columns],
        "model": model_info,
    }
    explanation = explain.build_explanation(ctx)

    primary, cards = _metric_cards(task, m, cv_mean, cv_std)
    if task == "clustering" and spec.id != "dbscan":
        cards = [c for c in cards if c["key"] != "noise_ratio"]
    if task == "classification" and (m.get("top_k") or {}).get("value") is None:
        cards = [c for c in cards if c["key"] != "top_k"]
    if task == "classification" and m.get("brier") is None:
        cards = [c for c in cards if c["key"] != "brier"]

    run_id = "run_" + uuid.uuid4().hex[:10]
    total_ms = (time.perf_counter() - t0) * 1000

    predictions_full = None
    if task == "classification":
        predictions_full = {
            "index": [int(i) if isinstance(i, (int, np.integer)) else str(i) for i in X_test.index],
            "true": [str(prepared.classes[int(v)]) for v in y_test],
            "pred": [str(prepared.classes[int(v)]) for v in y_pred],
        }
    elif task == "regression":
        predictions_full = {
            "index": [int(i) if isinstance(i, (int, np.integer)) else str(i) for i in X_test.index],
            "true": [round(float(v), 5) for v in y_test],
            "pred": [round(float(v), 5) for v in y_pred],
        }

    has_model = False
    try:
        joblib.dump(pipe, runs_dir() / f"{run_id}.model.joblib")
        has_model = True
    except Exception:  # noqa: BLE001
        has_model = False

    result = {
        "id": run_id,
        "created_at": _now(),
        "algorithm": {
            "id": spec.id, "name": spec.name, "task": spec.task,
            "group": spec.group, "summary": spec.summary,
            "knowledge_id": spec.knowledge_id,
        },
        "dataset": {
            "id": dataset_id, "name": meta.get("name"),
            "n_rows": meta.get("profile", {}).get("n_rows"),
            "n_cols": meta.get("profile", {}).get("n_cols"),
        },
        "config": {
            "target": target,
            "features": [str(c) for c in X.columns],
            "params": params,
            "preprocessing": cfg.model_dump(),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "cv_k": cv_k,
        },
        "metrics": {
            "primary": primary,
            "cards": [c for c in cards if c.get("value") is not None],
            "details": m,
            "cv_mean": _safe_float(cv_mean),
            "cv_std": _safe_float(cv_std),
        },
        "tables": {"items": tables},
        "model": model_info,
        "charts": chart_list,
        "explanation": explanation,
        "importance": [{"name": n, "value": round(float(v), 5)} for n, v in importance],
        "importance_method": importance_method,
        "classes": labels_out,
        "predictions_full": predictions_full,
        "prediction_review": _prediction_review(prediction, m, task),
        "worksheet": "",
        "has_model": has_model,
        "timing": {
            "fit_ms": int(fit_ms),
            "total_ms": int(total_ms),
        },
    }

    summary = {
        "primary_label": primary["label"],
        "primary_value": primary["value"],
        "primary_format": primary["format"],
        "headline": explanation["headline"],
        "level": explanation["diagnostics"][0]["level"] if explanation["diagnostics"] else "info",
    }
    storage.save_run(
        {
            "id": run_id,
            "dataset_id": dataset_id,
            "dataset_name": meta.get("name"),
            "algorithm_id": spec.id,
            "algorithm_name": spec.name,
            "task": spec.task,
            "params": params,
            "config": result["config"],
            "summary": summary,
            "created_at": result["created_at"],
            "duration_ms": int(total_ms),
        },
        result,
    )
    return result


# ---------------------------------------------------------------- 表格工具

def _per_class_table(rows: list[dict]) -> dict:
    return analysis.table(
        "per_class", "分类别指标",
        [
            {"key": "label", "label": "类别"},
            {"key": "precision", "label": "精确率", "align": "right"},
            {"key": "recall", "label": "召回率", "align": "right"},
            {"key": "f1", "label": "F1", "align": "right"},
            {"key": "support", "label": "样本数", "align": "right"},
        ],
        rows,
        note="精确率 = 判为该类的里面有多少是真的；召回率 = 该类里被抓回多少。"
             "某一类召回特别低，说明它被系统性漏判；精确率低，说明别的类被误判成它。",
        group="evaluation",
    )


def _importance_table(importance, std, method: str) -> dict:
    items = []
    for i, (name, value) in enumerate(importance):
        s = float(std[i]) if std and i < len(std) else None
        items.append((name, float(value), s))
    items.sort(key=lambda t: abs(t[1]), reverse=True)
    rows = [{"feature": n, "value": round(v, 4),
             "std": None if s is None else round(s, 4)} for n, v, s in items]
    method_label = {"coef": "系数", "impurity": "不纯度重要性", "permutation": "置换重要性"}.get(method or "", "重要性")
    return analysis.table(
        "importance", f"特征重要性（{method_label}）",
        [
            {"key": "feature", "label": "特征"},
            {"key": "value", "label": method_label, "align": "right"},
            {"key": "std", "label": "标准差", "align": "right"},
        ],
        rows,
        note="重要不等于因果。置换重要性的标准差大，说明这个估计不稳；"
             "不纯度重要性偏爱高基数特征；系数只在标准化后可比。",
        group="model",
    )


def _pdp_charts(pipe, X: pd.DataFrame, task: str, classes, importance) -> list[dict]:
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    if not num_cols:
        return []
    names = [n for n, _ in sorted(importance, key=lambda kv: abs(kv[1]), reverse=True)] if importance else []
    ranked = [c for c in names if c in num_cols] + [c for c in num_cols if c not in names]
    out = []
    for feature in ranked[:2]:
        c = analysis.pdp_chart(pipe, X, feature, task, classes)
        if c:
            out.append(c)
    return out


def _learning_curve(pipe, X, y, scoring: str, label: str, seed: int):
    if len(X) > LEARNING_CURVE_MAX_ROWS or len(X) < 30:
        return None
    try:
        sizes, train_scores, test_scores = learning_curve(
            pipe, X, y, train_sizes=np.array([0.4, 0.7, 1.0]), cv=3,
            scoring=scoring, n_jobs=1, shuffle=True, random_state=seed,
        )
        return charts.learning_curve_chart(
            sizes, train_scores.mean(axis=1), test_scores.mean(axis=1), label
        )
    except Exception:  # noqa: BLE001
        return None


def _boundary(pipe, spec: AlgorithmSpec, params: dict, X: pd.DataFrame, y, classes) -> dict | None:
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    if len(num_cols) < 2:
        return None
    cols = num_cols[:2]
    X2 = X[cols].astype(float).copy()
    X2 = X2.fillna(X2.median())
    try:
        est = spec.builder(params)
        p2 = prep.build_pipeline(est, X2, "standard", "median")
        p2.fit(X2, y)
        return charts.boundary_png(p2, X2.to_numpy(), np.asarray(y), [str(c) for c in classes],
                                   cols[0], cols[1], feature_names=cols)
    except Exception:  # noqa: BLE001
        return None


def _elbow(X: pd.DataFrame, cfg) -> dict | None:
    try:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score

        n = len(X)
        ks = list(range(2, min(9, max(3, n // 20) + 2)))
        ks = [k for k in ks if k < n]
        inertias, sils = [], []
        for k in ks:
            km = KMeans(n_clusters=k, n_init=10, random_state=42)
            p = prep.build_pipeline(km, X, cfg.scaling, cfg.missing)
            p.fit(X)
            Xt = p[:-1].transform(X)
            inertias.append(float(p.named_steps["model"].inertia_))
            try:
                sils.append(round(float(silhouette_score(Xt, p.named_steps["model"].labels_)), 4))
            except Exception:  # noqa: BLE001
                sils.append(None)
        return charts.elbow_chart(ks, inertias, sils)
    except Exception:  # noqa: BLE001
        return None
