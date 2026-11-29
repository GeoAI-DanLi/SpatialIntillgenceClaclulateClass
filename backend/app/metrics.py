"""指标计算（与 sklearn 对齐，额外提供教学用的基线）。"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    calinski_harabasz_score,
    cohen_kappa_score,
    confusion_matrix,
    davies_bouldin_score,
    explained_variance_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    max_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
    top_k_accuracy_score,
)


def _f(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if np.isnan(v) or np.isinf(v):
        return None
    return round(v, 4)


def classification_metrics(y_true, y_pred, y_proba, classes, y_train, y_pred_train,
                           proba_is_real: bool = True) -> dict:
    labels = list(range(len(classes)))
    n_classes = len(classes)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = []
    p, r, f, s = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0), \
        recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0), \
        f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0), \
        np.bincount(np.asarray(y_true, dtype=int), minlength=n_classes)
    for i in range(n_classes):
        per_class.append({
            "label": str(classes[i]), "precision": _f(p[i]), "recall": _f(r[i]),
            "f1": _f(f[i]), "support": int(s[i]),
        })

    roc = None
    if y_proba is not None:
        try:
            if n_classes == 2:
                roc = _f(roc_auc_score(y_true, y_proba[:, 1]))
            else:
                roc = _f(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
        except ValueError:
            roc = None

    ll = None
    if y_proba is not None and proba_is_real:
        try:
            ll = _f(log_loss(y_true, y_proba, labels=labels))
        except ValueError:
            ll = None

    counts = np.bincount(np.asarray(y_true, dtype=int), minlength=n_classes)
    baseline = float(counts.max() / max(counts.sum(), 1))

    kappa = mcc = brier = topk = None
    try:
        kappa = _f(cohen_kappa_score(y_true, y_pred))
    except ValueError:
        kappa = None
    try:
        mcc = _f(matthews_corrcoef(y_true, y_pred))
    except ValueError:
        mcc = None
    if n_classes == 2 and y_proba is not None and proba_is_real:
        try:
            brier = _f(brier_score_loss(y_true, y_proba[:, 1]))
        except ValueError:
            brier = None
    if n_classes > 3 and y_proba is not None:
        try:
            k = min(3, n_classes)
            topk = {"k": k, "value": _f(top_k_accuracy_score(y_true, y_proba, k=k, labels=labels))}
        except ValueError:
            topk = None

    return {
        "accuracy": _f(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": _f(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": _f(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": _f(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": _f(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": _f(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc": roc,
        "log_loss": ll,
        "cohen_kappa": kappa,
        "mcc": mcc,
        "brier": brier,
        "top_k": topk,
        "train_score": _f(accuracy_score(y_train, y_pred_train)),
        "test_score": _f(accuracy_score(y_true, y_pred)),
        "baseline_accuracy": _f(baseline),
        "n_test": int(len(y_true)),
        "n_train": int(len(y_train)),
        "confusion": cm.tolist(),
        "per_class": per_class,
        "class_support": [int(c) for c in counts],
    }


def regression_metrics(y_true, y_pred, y_train, y_pred_train) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    resid = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    mape = None
    if np.all(np.abs(np.asarray(y_true, dtype=float)) > 1e-9):
        try:
            mape = _f(mean_absolute_percentage_error(y_true, y_pred))
        except ValueError:
            mape = None
    skew = None
    if len(resid) > 2 and resid.std() > 0:
        try:
            from scipy.stats import skew as _skew
            skew = _f(_skew(resid))
        except Exception:  # noqa: BLE001
            skew = None
    return {
        "r2": _f(r2_score(y_true, y_pred)),
        "mae": _f(mean_absolute_error(y_true, y_pred)),
        "mse": _f(mse),
        "rmse": _f(np.sqrt(mse)),
        "explained_variance": _f(explained_variance_score(y_true, y_pred)),
        "mape": mape,
        "medae": _f(median_absolute_error(y_true, y_pred)),
        "max_error": _f(max_error(y_true, y_pred)),
        "train_score": _f(r2_score(y_train, y_pred_train)),
        "test_score": _f(r2_score(y_true, y_pred)),
        "n_test": int(len(y_true)),
        "n_train": int(len(y_train)),
        "residual_mean": _f(resid.mean()),
        "residual_std": _f(resid.std(ddof=0)),
        "residual_skew": skew,
        "target_mean": _f(np.mean(y_true)),
        "target_std": _f(np.std(y_true, ddof=0)),
    }


def clustering_metrics(X, labels) -> dict:
    labels = np.asarray(labels)
    unique = sorted(set(labels.tolist()))
    n_clusters = len([u for u in unique if u != -1])
    noise_ratio = float(np.mean(labels == -1)) if -1 in unique else 0.0
    sizes = {("噪声" if u == -1 else f"簇{u}"): int(np.sum(labels == u)) for u in unique}
    sil = ch = db = None
    if 1 < n_clusters < len(labels):
        try:
            sil = _f(silhouette_score(X, labels))
        except Exception:  # noqa: BLE001
            sil = None
        try:
            ch = _f(calinski_harabasz_score(X, labels))
        except Exception:  # noqa: BLE001
            ch = None
        try:
            db = _f(davies_bouldin_score(X, labels))
        except Exception:  # noqa: BLE001
            db = None
    return {
        "n_clusters": n_clusters,
        "silhouette": sil,
        "calinski_harabasz": ch,
        "davies_bouldin": db,
        "noise_ratio": round(noise_ratio, 4),
        "sizes": sizes,
        "n_samples": int(len(labels)),
    }


def reduction_metrics(model, X) -> dict:
    out: dict = {"n_components": int(getattr(model, "n_components_", 0) or 0)}
    evr = getattr(model, "explained_variance_ratio_", None)
    if evr is not None:
        cum = np.cumsum(evr)
        out["explained_variance"] = [_f(v) for v in evr]
        out["cumulative"] = [_f(v) for v in cum]
        out["total_explained"] = _f(cum[-1])
    kl = getattr(model, "kl_divergence_", None)
    if kl is not None:
        out["kl_divergence"] = _f(kl)
    try:
        from sklearn.manifold import trustworthiness
        if X.shape[1] > 2 and len(X) > 20:
            emb = model.transform(X) if hasattr(model, "transform") else model.embedding_
            out["trustworthiness"] = _f(trustworthiness(X, emb, n_neighbors=10))
    except Exception:  # noqa: BLE001
        pass
    sv = getattr(model, "singular_values_", None)
    if sv is not None:
        out["singular_values"] = [_f(v) for v in sv]
    try:
        if hasattr(model, "transform") and hasattr(model, "inverse_transform"):
            Xt = model.transform(X)
            rec = model.inverse_transform(Xt)
            out["reconstruction_mse"] = _f(mean_squared_error(X, rec))
    except Exception:  # noqa: BLE001
        pass
    return out
