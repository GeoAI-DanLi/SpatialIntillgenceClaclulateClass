"""生成与页面配置等价的 sklearn 代码，供学生对照学习。"""
from __future__ import annotations

from typing import Any

ESTIMATORS: dict[str, tuple[str, str]] = {
    "knn": ("sklearn.neighbors", "KNeighborsClassifier"),
    "logistic": ("sklearn.linear_model", "LogisticRegression"),
    "decision_tree": ("sklearn.tree", "DecisionTreeClassifier"),
    "random_forest": ("sklearn.ensemble", "RandomForestClassifier"),
    "svm": ("sklearn.svm", "SVC"),
    "naive_bayes": ("sklearn.naive_bayes", "GaussianNB"),
    "mlp": ("sklearn.neural_network", "MLPClassifier"),
    "mlp_reg": ("sklearn.neural_network", "MLPRegressor"),
    "linear": ("sklearn.linear_model", "LinearRegression"),
    "ridge": ("sklearn.linear_model", "Ridge"),
    "lasso": ("sklearn.linear_model", "Lasso"),
    "tree_reg": ("sklearn.tree", "DecisionTreeRegressor"),
    "forest_reg": ("sklearn.ensemble", "RandomForestRegressor"),
    "kmeans": ("sklearn.cluster", "KMeans"),
    "agglomerative": ("sklearn.cluster", "AgglomerativeClustering"),
    "dbscan": ("sklearn.cluster", "DBSCAN"),
    "pca": ("sklearn.decomposition", "PCA"),
    "tsne": ("sklearn.manifold", "TSNE"),
}


def _params_literal(params: dict[str, Any]) -> str:
    if not params:
        return ""
    parts = []
    for k, v in params.items():
        if k == "hidden_layer_sizes" and isinstance(v, str):
            nums = [int(x.strip()) for x in v.replace("，", ",").split(",") if x.strip()]
            literal = "(" + ", ".join(str(n) for n in nums) + ("," if len(nums) == 1 else "") + ")"
            parts.append(f"{k}={literal}")
        else:
            parts.append(f"{k}={v!r}")
    return ", ".join(parts)


def build_code(result: dict[str, Any]) -> str:
    alg = result["algorithm"]
    spec_id = alg["id"]
    module, cls = ESTIMATORS.get(spec_id, ("sklearn", "Estimator"))
    task = alg["task"]
    cfg = result["config"]
    features = cfg["features"]
    target = cfg["target"]
    params = cfg["params"]
    pre = cfg["preprocessing"]
    seed = pre.get("seed", 42)
    test_size = pre.get("test_size", 0.25)
    scaling = pre.get("scaling", "standard")
    missing = pre.get("missing", "median")

    lines: list[str] = [
        "import pandas as pd",
        "from sklearn.model_selection import train_test_split",
        "from sklearn.pipeline import Pipeline",
        "from sklearn.compose import ColumnTransformer, TransformedTargetRegressor",
        "from sklearn.impute import SimpleImputer",
        "from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, LabelEncoder",
        f"from {module} import {cls}",
        "",
        'df = pd.read_csv("your_data.csv")   # 换成你的数据文件',
        f"features = {features!r}",
    ]
    if task in ("classification", "regression"):
        lines += [
            f"target = {target!r}",
            "X = df[features]",
            "y = df[target]",
            "",
            "# 特征类型",
            'numeric = X.select_dtypes(include="number").columns.tolist()',
            "categorical = [c for c in X.columns if c not in numeric]",
            "",
        ]
        if task == "classification":
            lines += [
                "# 分类标签转成 0/1/2…",
                "le = LabelEncoder()",
                "y = le.fit_transform(y.astype(str))",
                "",
            ]
        lines += [
            f"X_train, X_test, y_train, y_test = train_test_split(",
            f"    X, y, test_size={test_size}, random_state={seed}"
            + (", stratify=y" if task == "classification" else ""),
            ")",
            "",
        ]
    else:
        lines += ["X = df[features]", ""]

    scaler = "StandardScaler()" if scaling == "standard" else "MinMaxScaler()" if scaling == "minmax" else None
    params_literal = _params_literal(params)
    if spec_id == "mlp_reg":
        model_expr = (
            f"TransformedTargetRegressor(regressor={cls}({params_literal}), "
            "transformer=StandardScaler())"
        )
    else:
        model_expr = f"{cls}({params_literal})"
    num_steps = [f'("impute", SimpleImputer(strategy="{"median" if missing == "median" else "most_frequent"}"))']
    if scaler:
        num_steps.append(f'("scale", {scaler})')
    lines += [
        "pre = ColumnTransformer([",
        f'    ("num", Pipeline([{", ".join(num_steps)}]), numeric),',
        '    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),',
        '                      ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),',
        "])",
        "",
        "model = Pipeline([",
        '    ("prep", pre),',
        f'    ("model", {model_expr}),',
        "])",
    ]

    if task in ("classification", "regression"):
        lines += [
            "model.fit(X_train, y_train)",
            "pred = model.predict(X_test)",
            "",
        ]
        if task == "classification":
            lines += [
                "from sklearn.metrics import accuracy_score, classification_report, confusion_matrix",
                'print("准确率：", accuracy_score(y_test, pred))',
                'print("混淆矩阵：\\n", confusion_matrix(y_test, pred))',
                'print(classification_report(y_test, pred, target_names=le.classes_))',
            ]
        else:
            lines += [
                "from sklearn.metrics import r2_score, mean_absolute_error",
                'print("R²：", r2_score(y_test, pred))',
                'print("MAE：", mean_absolute_error(y_test, pred))',
            ]
    else:
        lines += ["X_scaled = pre.fit_transform(X)"]
        if task == "clustering":
            lines += [
                f"model = {cls}({_params_literal(params)})",
                "labels = model.fit_predict(X_scaled)",
                'print(pd.Series(labels).value_counts())',
            ]
            if spec_id in ("kmeans", "agglomerative"):
                lines += [
                    "from sklearn.metrics import silhouette_score",
                    'print("轮廓系数：", silhouette_score(X_scaled, labels))',
                ]
        else:
            lines += [
                f"model = {cls}({_params_literal(params)})",
                "Z = model.fit_transform(X_scaled)",
                'print("累计解释方差：", model.explained_variance_ratio_.sum())',
            ]

    return "\n".join(lines) + "\n"
