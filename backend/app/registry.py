"""算法注册表：一份声明同时驱动后端训练、前端表单与解释文案。

新增算法只需要在这里加一个 AlgorithmSpec，并补一张知识卡。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.manifold import TSNE
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


@dataclass(frozen=True)
class ParamSpec:
    key: str
    label: str
    type: str  # int | float | bool | choice
    default: Any
    help: str = ""
    effect: str = ""
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: tuple[tuple[Any, str], ...] | None = None
    nullable: bool = False  # 支持“不限”（None）
    unit: str = ""


@dataclass(frozen=True)
class AlgorithmSpec:
    id: str
    name: str
    task: str  # classification | regression | clustering | reduction
    group: str
    summary: str
    builder: Callable[[dict[str, Any]], Any]
    params: tuple[ParamSpec, ...] = ()
    needs_scaling: bool = False
    proba: bool = False
    importance: str = "none"  # none | coef | impurity | permutation
    boundary: bool = False
    notes: str = ""
    knowledge_id: str = ""

    def defaults(self) -> dict[str, Any]:
        return {p.key: p.default for p in self.params}


# ---------------------------------------------------------------- 估计器工厂

def _knn(p):
    return KNeighborsClassifier(
        n_neighbors=int(p["n_neighbors"]),
        weights=p.get("weights", "uniform"),
        p=int(p.get("p", 2)),
    )


def _logistic(p):
    penalty = p.get("penalty", "l2")
    solver = "liblinear" if penalty == "l1" else "lbfgs"
    return LogisticRegression(
        C=float(p["C"]),
        l1_ratio=1.0 if penalty == "l1" else 0.0,
        solver=solver,
        max_iter=int(p.get("max_iter", 1000)),
        class_weight=p.get("class_weight") or None,
    )


def _tree(p):
    return DecisionTreeClassifier(
        criterion=p.get("criterion", "gini"),
        max_depth=p.get("max_depth") if p.get("max_depth") not in ("", 0) else None,
        min_samples_split=int(p.get("min_samples_split", 2)),
        min_samples_leaf=int(p.get("min_samples_leaf", 1)),
        class_weight=p.get("class_weight") or None,
        random_state=42,
    )


def _forest(p):
    return RandomForestClassifier(
        n_estimators=int(p["n_estimators"]),
        max_depth=p.get("max_depth") or None,
        min_samples_leaf=int(p.get("min_samples_leaf", 1)),
        max_features=p.get("max_features") or None,
        class_weight=p.get("class_weight") or None,
        random_state=42,
        n_jobs=1,
    )


def _svm(p):
    return SVC(
        C=float(p["C"]),
        kernel=p.get("kernel", "rbf"),
        gamma=p.get("gamma", "scale"),
        degree=int(p.get("degree", 3)),
        class_weight=p.get("class_weight") or None,
        random_state=42,
    )


def _gnb(p):
    return GaussianNB(var_smoothing=float(p.get("var_smoothing", 1e-9)))


def _linear(p):
    return LinearRegression(fit_intercept=bool(p.get("fit_intercept", True)))


def _ridge(p):
    return Ridge(alpha=float(p["alpha"]), fit_intercept=bool(p.get("fit_intercept", True)))


def _lasso(p):
    return Lasso(
        alpha=float(p["alpha"]),
        fit_intercept=bool(p.get("fit_intercept", True)),
        max_iter=int(p.get("max_iter", 5000)),
    )


def _tree_reg(p):
    return DecisionTreeRegressor(
        criterion=p.get("criterion", "squared_error"),
        max_depth=p.get("max_depth") or None,
        min_samples_leaf=int(p.get("min_samples_leaf", 1)),
        random_state=42,
    )


def _forest_reg(p):
    return RandomForestRegressor(
        n_estimators=int(p["n_estimators"]),
        max_depth=p.get("max_depth") or None,
        min_samples_leaf=int(p.get("min_samples_leaf", 1)),
        max_features=p.get("max_features") or None,
        random_state=42,
        n_jobs=1,
    )


def _hidden_layers(value: Any) -> tuple[int, ...]:
    if isinstance(value, (tuple, list)):
        return tuple(max(1, int(v)) for v in value) or (64,)
    parts = str(value or "64").replace("，", ",").split(",")
    return tuple(max(1, int(x.strip())) for x in parts if x.strip()) or (64,)


def _mlp(p):
    return MLPClassifier(
        hidden_layer_sizes=_hidden_layers(p.get("hidden_layer_sizes", "64")),
        activation=p.get("activation", "relu"),
        alpha=float(p.get("alpha", 1e-4)),
        learning_rate_init=float(p.get("learning_rate_init", 1e-3)),
        max_iter=int(p.get("max_iter", 500)),
        early_stopping=False,
        random_state=42,
    )


def _mlp_reg(p):
    # 目标值量级可能很大（房价/疾病进展），包一层 y 标准化再反变换。
    from sklearn.compose import TransformedTargetRegressor

    return TransformedTargetRegressor(
        regressor=MLPRegressor(
            hidden_layer_sizes=_hidden_layers(p.get("hidden_layer_sizes", "64")),
            activation=p.get("activation", "relu"),
            alpha=float(p.get("alpha", 1e-4)),
            learning_rate_init=float(p.get("learning_rate_init", 1e-3)),
            max_iter=int(p.get("max_iter", 500)),
            early_stopping=False,
            random_state=42,
        ),
        transformer=StandardScaler(),
    )


def _kmeans(p):
    return KMeans(
        n_clusters=int(p["n_clusters"]),
        init=p.get("init", "k-means++"),
        n_init=int(p.get("n_init", 10)),
        max_iter=int(p.get("max_iter", 300)),
        random_state=42,
    )


def _agglo(p):
    linkage = p.get("linkage", "ward")
    metric = p.get("metric", "euclidean")
    if linkage == "ward":
        metric = "euclidean"
    return AgglomerativeClustering(
        n_clusters=int(p["n_clusters"]), linkage=linkage, metric=metric
    )


def _dbscan(p):
    return DBSCAN(
        eps=float(p["eps"]),
        min_samples=int(p["min_samples"]),
        metric=p.get("metric", "euclidean"),
    )


def _pca(p):
    return PCA(n_components=int(p["n_components"]), whiten=bool(p.get("whiten", False)))


def _tsne(p):
    return TSNE(
        n_components=2,
        perplexity=float(p.get("perplexity", 30)),
        learning_rate=float(p.get("learning_rate", 200)),
        max_iter=int(p.get("max_iter", 1000)),
        init=p.get("init", "pca"),
        random_state=42,
    )


# ---------------------------------------------------------------- 参数声明

_CW = ParamSpec(
    "class_weight", "类别权重", "choice", None,
    help="类别不平衡时，让少数类在损失函数里更“值钱”。",
    effect="设为 balanced 会按类别频率自动加权，通常提升少数类召回，但整体准确率可能下降。",
    choices=(("none", "不加权"), ("balanced", "自动平衡")),
)

_MLP_PARAMS = (
    ParamSpec("hidden_layer_sizes", "隐藏层结构", "choice", "64",
              help="每层神经元个数，用逗号分隔；例如 128,64 表示两层。",
              effect="层数/宽度越大，模型容量越大，越容易过拟合，训练也越慢。",
              choices=(("32", "32（一层）"), ("64", "64（默认）"),
                       ("128,64", "128 → 64（两层）"), ("64,32", "64 → 32（两层）"))),
    ParamSpec("activation", "激活函数", "choice", "relu",
              help="隐藏层如何把加权和变成非线性输出。",
              effect="ReLU 快且常用；tanh 输出有界，适合小数据；Sigmoid 容易梯度消失。",
              choices=(("relu", "ReLU"), ("tanh", "Tanh"), ("logistic", "Sigmoid"))),
    ParamSpec("alpha", "L2 正则 alpha", "float", 0.0001, min=0.000001, max=0.1, step=0.0001,
              help="权重衰减强度，越大模型越简单。",
              effect="alpha 太小容易过拟合；太大则欠拟合、训练不稳定。"),
    ParamSpec("learning_rate_init", "初始学习率", "float", 0.001, min=0.0001, max=0.1, step=0.0001,
              help="Adam 每次更新的步长。",
              effect="太大震荡不收敛，太小训练慢、容易停在平台。"),
    ParamSpec("max_iter", "最大迭代轮数", "int", 500, min=100, max=2000, step=100,
              help="最多训练多少轮；轮数太少会欠拟合，太多会过拟合。",
              effect="数据复杂时调大；小数据上 300–500 通常够用。"),
)


ALGORITHMS: dict[str, AlgorithmSpec] = {}


def _register(spec: AlgorithmSpec) -> None:
    ALGORITHMS[spec.id] = spec


_register(AlgorithmSpec(
    id="knn", name="K 近邻", task="classification", group="基于实例",
    summary="找离新样本最近的 k 个邻居，让它们投票决定类别。",
    builder=_knn, needs_scaling=True, proba=True, importance="permutation", boundary=True,
    knowledge_id="knn",
    params=(
        ParamSpec("n_neighbors", "邻居数 k", "int", 5, min=1, max=50, step=1,
                  help="参与投票的邻居个数。",
                  effect="k 越小，边界越碎、越容易过拟合；k 越大，边界越平滑、偏差越大。"),
        ParamSpec("weights", "投票权重", "choice", "uniform",
                  help="距离近的邻居是否说话更算数。",
                  effect="distance 让近邻权重更高，边界更贴合局部结构。",
                  choices=(("uniform", "等权投票"), ("distance", "按距离加权"))),
        ParamSpec("p", "距离度量", "choice", 2,
                  help="p=2 是欧氏距离，p=1 是曼哈顿距离。",
                  effect="曼哈顿距离对异常值更稳健，边界更方正。",
                  choices=((2, "欧氏距离 (p=2)"), (1, "曼哈顿距离 (p=1)"))),
    ),
))

_register(AlgorithmSpec(
    id="logistic", name="逻辑回归", task="classification", group="线性模型",
    summary="用一条（超）平面分开两类，并把距离转成概率。",
    builder=_logistic, needs_scaling=True, proba=True, importance="coef", boundary=True,
    knowledge_id="logistic",
    params=(
        ParamSpec("C", "正则化强度 C", "float", 1.0, min=0.001, max=100.0, step=0.001,
                  help="C 是正则化系数的倒数：C 越大，正则越弱。",
                  effect="C 很大时几乎不正则，容易过拟合；C 很小时系数被压向 0，模型更简单。"),
        ParamSpec("penalty", "正则类型", "choice", "l2",
                  help="L2 让系数整体变小，L1 会把部分系数压成 0。",
                  effect="L1 可以做特征选择（稀疏解），L2 更稳定。",
                  choices=(("l2", "L2（岭）"), ("l1", "L1（套索）"))),
        _CW,
        ParamSpec("max_iter", "最大迭代次数", "int", 1000, min=100, max=5000, step=100,
                  help="优化器最多迭代多少轮。",
                  effect="数据未标准化或 C 很大时可能需要调大。"),
    ),
))

_register(AlgorithmSpec(
    id="decision_tree", name="决策树", task="classification", group="树模型",
    summary="用一串“是/否”问题把样本一层层分到叶子节点。",
    builder=_tree, proba=True, importance="impurity", boundary=True,
    knowledge_id="decision_tree",
    params=(
        ParamSpec("criterion", "分裂准则", "choice", "gini",
                  help="评价一次划分好不好的标准。",
                  effect="gini 与 entropy 结果通常接近；entropy 对类别分布更敏感。",
                  choices=(("gini", "基尼不纯度"), ("entropy", "信息熵"))),
        ParamSpec("max_depth", "最大深度", "int", 3, min=1, max=20, step=1,
                  nullable=True, help="树最多长几层。留空表示不限制。",
                  effect="深度越大拟合能力越强，也越容易记住噪声。"),
        ParamSpec("min_samples_split", "最小分裂样本数", "int", 2, min=2, max=100, step=1,
                  help="一个节点至少有多少样本才允许继续分裂。",
                  effect="调大可以抑制过拟合。"),
        ParamSpec("min_samples_leaf", "叶子最小样本数", "int", 1, min=1, max=100, step=1,
                  help="每个叶子至少保留多少样本。",
                  effect="调大让树更平滑，对异常点更不敏感。"),
        _CW,
    ),
))

_register(AlgorithmSpec(
    id="random_forest", name="随机森林", task="classification", group="树模型",
    summary="训练很多棵各自看不同特征的树，再投票。",
    builder=_forest, proba=True, importance="impurity", boundary=True,
    knowledge_id="random_forest",
    params=(
        ParamSpec("n_estimators", "树的数量", "int", 100, min=10, max=500, step=10,
                  help="森林里有多少棵树。",
                  effect="树越多结果越稳，但训练更慢；超过一定数量收益递减。"),
        ParamSpec("max_depth", "最大深度", "int", 6, min=1, max=30, step=1, nullable=True,
                  help="每棵树最多长几层。留空表示不限制。"),
        ParamSpec("max_features", "每次分裂看的特征数", "choice", "sqrt",
                  help="每棵树在每次分裂时随机抽取多少特征。",
                  effect="越小，树之间差异越大、整体方差越低；太小会欠拟合。",
                  choices=(("sqrt", "√特征数"), ("log2", "log2 特征数"), (None, "全部特征"))),
        ParamSpec("min_samples_leaf", "叶子最小样本数", "int", 1, min=1, max=50, step=1,
                  help="每棵树叶子至少保留多少样本。"),
        _CW,
    ),
))

_register(AlgorithmSpec(
    id="mlp", name="BP 神经网络", task="classification", group="神经网络",
    summary="多层感知机：隐藏层做非线性变换，输出层 softmax，反向传播训练。",
    builder=_mlp, needs_scaling=True, proba=True, importance="permutation", boundary=True,
    knowledge_id="mlp",
    notes="对特征尺度、学习率和随机种子都敏感；小样本上通常不如树模型稳定。",
    params=_MLP_PARAMS,
))

_register(AlgorithmSpec(
    id="svm", name="支持向量机", task="classification", group="间隔模型",
    summary="找一条尽可能宽的“隔离带”，只由边界附近的样本决定。",
    builder=_svm, needs_scaling=True, proba=True, importance="permutation", boundary=True,
    knowledge_id="svm",
    params=(
        ParamSpec("C", "惩罚系数 C", "float", 1.0, min=0.01, max=100.0, step=0.01,
                  help="容忍多少分类错误：C 越大越不容忍。",
                  effect="C 大 → 间隔窄、易过拟合；C 小 → 间隔宽、更稳健。"),
        ParamSpec("kernel", "核函数", "choice", "rbf",
                  help="把数据映射到高维后能否线性分开。",
                  effect="rbf 适合非线性边界；linear 快且可解释；poly 适合有交互特征的场景。",
                  choices=(("rbf", "RBF 高斯核"), ("linear", "线性核"), ("poly", "多项式核"), ("sigmoid", "Sigmoid 核"))),
        ParamSpec("gamma", "核宽度 gamma", "choice", "scale",
                  help="RBF 核的影响半径：gamma 越大，单个样本影响范围越小。",
                  effect="gamma 过大会围着每个点画小圈（过拟合），过小则边界接近直线。",
                  choices=(("scale", "自动 (1/n_features)"), ("auto", "1/n_features 不缩放"))),
        ParamSpec("degree", "多项式次数", "int", 3, min=2, max=6, step=1,
                  help="仅当核函数为多项式时生效。"),
        _CW,
    ),
))

_register(AlgorithmSpec(
    id="naive_bayes", name="朴素贝叶斯", task="classification", group="概率模型",
    summary="假设各特征独立，用贝叶斯公式算后验概率。",
    builder=_gnb, proba=True, importance="permutation", boundary=True, knowledge_id="naive_bayes",
    params=(
        ParamSpec("var_smoothing", "方差平滑", "float", 1e-9, min=1e-12, max=1e-2, step=1e-9,
                  help="加到方差上的小常数，防止除零并起到平滑作用。",
                  effect="调大相当于更强的平滑，会让概率更保守。"),
    ),
))

_register(AlgorithmSpec(
    id="linear", name="线性回归", task="regression", group="线性模型",
    summary="拟合一条直线（超平面），让误差平方和最小。",
    builder=_linear, needs_scaling=False, importance="coef", knowledge_id="linear_regression",
    params=(
        ParamSpec("fit_intercept", "拟合截距", "bool", True,
                  help="是否允许直线上下平移。",
                  effect="数据已中心化时可以关掉，通常保持开启。"),
    ),
))

_register(AlgorithmSpec(
    id="ridge", name="岭回归", task="regression", group="线性模型",
    summary="在线性回归上加 L2 惩罚，把系数整体压小。",
    builder=_ridge, needs_scaling=True, importance="coef", knowledge_id="ridge",
    params=(
        ParamSpec("alpha", "正则强度 α", "float", 1.0, min=0.0001, max=1000.0, step=0.0001,
                  help="惩罚有多重：α 越大，系数越接近 0。",
                  effect="α 太小接近普通线性回归；α 太大导致欠拟合。"),
        ParamSpec("fit_intercept", "拟合截距", "bool", True, help="是否允许整体平移。"),
    ),
))

_register(AlgorithmSpec(
    id="lasso", name="Lasso 回归", task="regression", group="线性模型",
    summary="用 L1 惩罚，把不重要的特征系数直接压成 0。",
    builder=_lasso, needs_scaling=True, importance="coef", knowledge_id="lasso",
    params=(
        ParamSpec("alpha", "正则强度 α", "float", 0.1, min=0.0001, max=100.0, step=0.0001,
                  help="惩罚有多重：α 越大，被压成 0 的系数越多。",
                  effect="α 过大会把有用特征也删掉，导致欠拟合。"),
        ParamSpec("fit_intercept", "拟合截距", "bool", True, help="是否允许整体平移。"),
    ),
))

_register(AlgorithmSpec(
    id="tree_reg", name="回归树", task="regression", group="树模型",
    summary="用阶梯状的分段常数去逼近目标值。",
    builder=_tree_reg, importance="impurity", knowledge_id="tree_regression",
    params=(
        ParamSpec("criterion", "分裂准则", "choice", "squared_error",
                  help="衡量划分后误差下降多少。",
                  effect="absolute_error 对异常值更稳健，但训练更慢。",
                  choices=(("squared_error", "均方误差"), ("friedman_mse", "Friedman MSE"), ("absolute_error", "绝对误差"))),
        ParamSpec("max_depth", "最大深度", "int", 4, min=1, max=20, step=1, nullable=True,
                  help="树最多长几层。留空表示不限制。"),
        ParamSpec("min_samples_leaf", "叶子最小样本数", "int", 1, min=1, max=100, step=1,
                  help="每个叶子至少保留多少样本。"),
    ),
))

_register(AlgorithmSpec(
    id="forest_reg", name="随机森林回归", task="regression", group="树模型",
    summary="很多棵回归树的预测取平均。",
    builder=_forest_reg, importance="impurity", knowledge_id="forest_regression",
    params=(
        ParamSpec("n_estimators", "树的数量", "int", 100, min=10, max=500, step=10,
                  help="森林里有多少棵树。"),
        ParamSpec("max_depth", "最大深度", "int", 8, min=1, max=30, step=1, nullable=True,
                  help="每棵树最多长几层。"),
        ParamSpec("min_samples_leaf", "叶子最小样本数", "int", 1, min=1, max=50, step=1,
                  help="每棵树叶子至少保留多少样本。"),
        ParamSpec("max_features", "每次分裂看的特征数", "choice", "sqrt",
                  help="每棵树每次分裂随机抽取多少特征。",
                  choices=(("sqrt", "√特征数"), ("log2", "log2 特征数"), (None, "全部特征"))),
    ),
))

_register(AlgorithmSpec(
    id="mlp_reg", name="BP 神经网络回归", task="regression", group="神经网络",
    summary="多层感知机做回归：隐藏层提取非线性特征，输出层直接给数值。",
    builder=_mlp_reg, needs_scaling=True, importance="permutation",
    knowledge_id="mlp_reg",
    notes="输出层没有激活函数；对目标尺度敏感，必要时先对 y 做变换。",
    params=_MLP_PARAMS,
))

_register(AlgorithmSpec(
    id="kmeans", name="K-Means 聚类", task="clustering", group="划分聚类",
    summary="反复把样本分配给最近的质心，再更新质心，直到稳定。",
    builder=_kmeans, needs_scaling=True, boundary=True, knowledge_id="kmeans",
    params=(
        ParamSpec("n_clusters", "簇数 k", "int", 3, min=2, max=10, step=1,
                  help="要把数据分成几簇。",
                  effect="k 太小会把不同簇合并，k 太大则把一个簇切碎。"),
        ParamSpec("init", "初始化方式", "choice", "k-means++",
                  help="初始质心怎么选。",
                  effect="k-means++ 让初始质心尽量分散，结果更稳定；random 可能落入局部最优。",
                  choices=(("k-means++", "k-means++"), ("random", "随机"))),
        ParamSpec("n_init", "重启次数", "int", 10, min=1, max=50, step=1,
                  help="换不同初始化跑多少遍，取最好的。"),
        ParamSpec("max_iter", "最大迭代次数", "int", 300, min=50, max=1000, step=50,
                  help="单次运行最多迭代多少轮。"),
    ),
))

_register(AlgorithmSpec(
    id="agglomerative", name="层次聚类", task="clustering", group="层次聚类",
    summary="开始时每个点自成一簇，然后不断合并最相近的两簇。",
    builder=_agglo, needs_scaling=True, boundary=True, knowledge_id="agglomerative",
    params=(
        ParamSpec("n_clusters", "簇数 k", "int", 3, min=2, max=10, step=1,
                  help="最终合并到几簇。"),
        ParamSpec("linkage", "合并准则", "choice", "ward",
                  help="用哪种距离衡量“两簇有多近”。",
                  effect="ward 让簇内方差最小，簇更紧凑；average/complete 对形状更宽容。",
                  choices=(("ward", "Ward（最小方差）"), ("average", "平均距离"), ("complete", "最远距离"))),
        ParamSpec("metric", "距离度量", "choice", "euclidean",
                  help="样本间距离怎么算。Ward 只支持欧氏距离。",
                  choices=(("euclidean", "欧氏距离"), ("manhattan", "曼哈顿距离"), ("cosine", "余弦距离"))),
    ),
))

_register(AlgorithmSpec(
    id="dbscan", name="DBSCAN", task="clustering", group="密度聚类",
    summary="把密度足够高的区域连成簇，稀疏区域标为噪声。",
    builder=_dbscan, needs_scaling=True, boundary=True, knowledge_id="dbscan",
    params=(
        ParamSpec("eps", "邻域半径 ε", "float", 0.5, min=0.05, max=5.0, step=0.05,
                  help="以样本为圆心，多大半径内算“邻居”。",
                  effect="ε 太小会把大量点当噪声，太大则所有簇连成一片。"),
        ParamSpec("min_samples", "核心点最少邻居数", "int", 5, min=2, max=50, step=1,
                  help="半径内至少有多少点，才算核心点。",
                  effect="调大要求更密，簇更少且噪声更多。"),
        ParamSpec("metric", "距离度量", "choice", "euclidean",
                  help="样本间距离怎么算。",
                  choices=(("euclidean", "欧氏距离"), ("manhattan", "曼哈顿距离"))),
    ),
))

_register(AlgorithmSpec(
    id="pca", name="主成分分析 PCA", task="reduction", group="线性降维",
    summary="找方差最大的几个正交方向，把数据投影过去。",
    builder=_pca, needs_scaling=True, boundary=True, knowledge_id="pca",
    params=(
        ParamSpec("n_components", "主成分个数", "int", 2, min=2, max=10, step=1,
                  help="保留几个方向。",
                  effect="保留越多信息越全，但二维图只能展示前两个。"),
        ParamSpec("whiten", "白化", "bool", False,
                  help="让各主成分方差都变成 1。",
                  effect="白化后各方向权重相同，有时能改善下游模型。"),
    ),
))

_register(AlgorithmSpec(
    id="tsne", name="t-SNE", task="reduction", group="非线性降维",
    summary="在二维平面上尽量保住样本之间的邻居关系。",
    builder=_tsne, needs_scaling=True, boundary=True, knowledge_id="tsne",
    params=(
        ParamSpec("perplexity", "困惑度", "float", 30.0, min=5.0, max=50.0, step=1.0,
                  help="大致相当于“每个点关心多少个邻居”。",
                  effect="太小关注局部、图碎成小块；太大会把结构揉成一团。经验值 5–50。"),
        ParamSpec("learning_rate", "学习率", "float", 200.0, min=10.0, max=1000.0, step=10.0,
                  help="优化步长。"),
        ParamSpec("max_iter", "迭代次数", "int", 1000, min=250, max=3000, step=250,
                  help="优化迭代多少轮。"),
        ParamSpec("init", "初始化", "choice", "pca",
                  help="初始二维坐标怎么来。",
                  choices=(("pca", "PCA 初始化"), ("random", "随机初始化"))),
    ),
))


# ---------------------------------------------------------------- 公共接口

def get_algorithm(algorithm_id: str) -> AlgorithmSpec:
    if algorithm_id not in ALGORITHMS:
        raise KeyError(f"未知算法：{algorithm_id}")
    return ALGORITHMS[algorithm_id]


def resolve_params(spec: AlgorithmSpec, provided: dict[str, Any]) -> dict[str, Any]:
    """合并默认值、类型转换、范围校验，返回可直接交给 builder 的参数字典。"""
    resolved: dict[str, Any] = {}
    for p in spec.params:
        raw = provided.get(p.key, p.default)
        if raw is None:
            if not p.nullable:
                raw = p.default
            resolved[p.key] = None
            continue
        try:
            if p.type == "int":
                value: Any = int(raw)
            elif p.type == "float":
                value = float(raw)
            elif p.type == "bool":
                value = bool(raw)
            else:
                value = raw
        except (TypeError, ValueError) as exc:
            raise ValueError(f"参数「{p.label}」的值 {raw!r} 不合法") from exc

        if p.type in ("int", "float") and p.min is not None and value < p.min:
            raise ValueError(f"参数「{p.label}」不能小于 {p.min}")
        if p.type in ("int", "float") and p.max is not None and value > p.max:
            raise ValueError(f"参数「{p.label}」不能大于 {p.max}")
        if p.choices is not None:
            allowed = [c[0] for c in p.choices]
            if value not in allowed:
                raise ValueError(f"参数「{p.label}」只能取 {allowed} 之一")
        resolved[p.key] = value
    # 允许透传未声明的键（便于实验），但不参与校验
    for k, v in provided.items():
        resolved.setdefault(k, v)
    return resolved


def to_dict(spec: AlgorithmSpec) -> dict[str, Any]:
    return {
        "id": spec.id,
        "name": spec.name,
        "task": spec.task,
        "group": spec.group,
        "summary": spec.summary,
        "needs_scaling": spec.needs_scaling,
        "proba": spec.proba,
        "importance": spec.importance,
        "boundary": spec.boundary,
        "notes": spec.notes,
        "knowledge_id": spec.knowledge_id,
        "defaults": spec.defaults(),
        "params": [
            {
                "key": p.key,
                "label": p.label,
                "type": p.type,
                "default": p.default,
                "help": p.help,
                "effect": p.effect,
                "min": p.min,
                "max": p.max,
                "step": p.step,
                "choices": [{"value": c[0], "label": c[1]} for c in (p.choices or ())],
                "nullable": p.nullable,
                "unit": p.unit,
            }
            for p in spec.params
        ],
    }


def list_algorithms() -> list[dict[str, Any]]:
    order = {"classification": 0, "regression": 1, "clustering": 2, "reduction": 3}
    specs = sorted(ALGORITHMS.values(), key=lambda s: (order.get(s.task, 9), s.name))
    return [to_dict(s) for s in specs]
