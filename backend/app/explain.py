"""解释引擎：把指标翻译成“现象 → 机制 → 判断 → 行动”。

设计原则：
1. 每条结论都必须带真实数字，不写空话；
2. 规则可枚举、可测试、可审计，不依赖大模型；
3. 兜底：即使没有任何规则触发，也一定给出指标解读与下一步建议。
"""
from __future__ import annotations

from typing import Any

from .registry import AlgorithmSpec

SEVERITY = {"error": 0, "warn": 1, "info": 2, "good": 3}


def _pct(v: float | None, nd: int = 1) -> str:
    if v is None:
        return "—"
    return f"{v * 100:.{nd}f}%"


def _num(v: float | None, nd: int = 3) -> str:
    if v is None:
        return "—"
    return f"{v:.{nd}f}"


def _diag(rid: str, level: str, title: str, detail: str, advice: str,
          evidence: str | None = None, action: dict | None = None) -> dict:
    return {"id": rid, "level": level, "title": title, "detail": detail,
            "advice": advice, "evidence": evidence or detail, "action": action}


def _action(spec: AlgorithmSpec, key: str, value: Any, label: str | None = None) -> dict | None:
    """生成“一键重跑”的参数动作，并做范围裁剪。"""
    param = next((p for p in spec.params if p.key == key), None)
    if param is None:
        return None
    if isinstance(value, (int, float)):
        if param.min is not None:
            value = max(param.min, value)
        if param.max is not None:
            value = min(param.max, value)
        if param.type == "int":
            value = int(round(value))
        else:
            value = round(float(value), 4)
    return {"param": key, "value": value,
            "label": label or f"把「{param.label}」设为 {value} 后重跑"}


def _overfit_action(spec: AlgorithmSpec, params: dict) -> dict | None:
    if spec.id in ("decision_tree", "tree_reg"):
        return _action(spec, "max_depth", 4)
    if spec.id in ("random_forest", "forest_reg"):
        return _action(spec, "max_depth", 6)
    if spec.id == "knn":
        return _action(spec, "n_neighbors", int(params.get("n_neighbors", 5)) * 2 + 1)
    if spec.id in ("logistic", "svm"):
        return _action(spec, "C", float(params.get("C", 1.0)) / 10.0)
    if spec.id in ("ridge", "lasso"):
        return _action(spec, "alpha", float(params.get("alpha", 1.0)) * 10)
    return None


def _underfit_action(spec: AlgorithmSpec, params: dict) -> dict | None:
    if spec.id in ("decision_tree", "tree_reg"):
        return _action(spec, "max_depth", 8)
    if spec.id == "knn":
        return _action(spec, "n_neighbors", max(1, int(params.get("n_neighbors", 5)) // 2))
    if spec.id in ("logistic", "svm"):
        return _action(spec, "C", float(params.get("C", 1.0)) * 10)
    if spec.id in ("ridge", "lasso"):
        return _action(spec, "alpha", max(0.0001, float(params.get("alpha", 1.0)) / 10))
    return None


def _looks_like_id(name: str) -> bool:
    import re

    low = str(name).lower()
    tokens = [t for t in re.split(r"[^a-z0-9\u4e00-\u9fa5]+", low) if t]
    if "id" in tokens:
        return True
    return any(k in low for k in ("编号", "序号", "rowid", "record_id", "proxy"))


def _advice_for_overfit(spec: AlgorithmSpec) -> str:
    mapping = {
        "decision_tree": "把「最大深度」限制在 3–5，或把「叶子最小样本数」调到 5–20。",
        "tree_reg": "把「最大深度」限制在 3–6，或调大「叶子最小样本数」。",
        "random_forest": "适当减小「最大深度」、调大「叶子最小样本数」，或减少树的数量看曲线是否收敛。",
        "forest_reg": "适当减小「最大深度」、调大「叶子最小样本数」。",
        "knn": "把 k 调大（比如从 5 到 15），或改用 distance 加权。",
        "logistic": "把正则化强度 C 调小（比如 1 → 0.1），让系数不要那么激进。",
        "svm": "把 C 调小，或把 RBF 的 gamma 调小，让边界更平滑。",
        "naive_bayes": "调大「方差平滑」，或先做特征选择去掉噪声特征。",
        "linear": "减少特征数量、检查共线性，或改用带正则的岭回归。",
        "ridge": "把 α 调大。",
        "lasso": "把 α 调大，让更多系数归零。",
    }
    return mapping.get(spec.id, "降低模型复杂度，或增加训练数据。")


def _advice_for_underfit(spec: AlgorithmSpec) -> str:
    mapping = {
        "knn": "把 k 调小，或改用距离加权；也检查特征是否已经标准化。",
        "logistic": "把 C 调大；如果边界明显非线性，换树模型或 RBF 核 SVM。",
        "linear": "线性模型可能不适合这份数据：加入交互/多项式特征，或改用树模型。",
        "ridge": "把 α 调小。",
        "lasso": "把 α 调小。",
        "decision_tree": "增大「最大深度」或减小「叶子最小样本数」。",
        "tree_reg": "增大「最大深度」或减小「叶子最小样本数」。",
        "naive_bayes": "朴素贝叶斯的独立假设可能不成立，换树模型或逻辑回归对照。",
    }
    return mapping.get(spec.id, "增加模型复杂度或补充更有信息量的特征。")


# ---------------------------------------------------------------- 分类规则

def _classification_rules(ctx: dict[str, Any]) -> list[dict]:
    m = ctx["metrics"]
    spec: AlgorithmSpec = ctx["spec"]
    out: list[dict] = []
    acc = m.get("accuracy") or 0.0
    train = m.get("train_score") or 0.0
    gap = train - acc
    n_test = m.get("n_test", 0)
    base = m.get("baseline_accuracy") or 0.0

    if gap >= 0.15:
        out.append(_diag(
            "overfit_gap", "warn", "明显的过拟合：训练集远好于测试集",
            f"训练集准确率 {_pct(train)}，测试集只有 {_pct(acc)}，相差 {gap * 100:.1f} 个百分点。"
            "说明模型把训练样本的细节（包括噪声）也记了下来，换一批数据就会掉分。",
            _advice_for_overfit(spec),
            action=_overfit_action(spec, ctx["params"]),
        ))
    elif gap >= 0.08 and train >= 0.9:
        out.append(_diag(
            "slight_overfit", "info", "有一点过拟合迹象",
            f"训练集 {_pct(train)}、测试集 {_pct(acc)}，相差 {gap * 100:.1f} 个百分点。"
            "差距还不致命，但模型已经开始记训练集的细节了。",
            _advice_for_overfit(spec),
            action=_overfit_action(spec, ctx["params"]),
        ))

    if train < 0.7 and acc < 0.75 and gap < 0.05:
        out.append(_diag(
            "underfit", "warn", "欠拟合：训练集本身就不够好",
            f"训练集准确率只有 {_pct(train)}，测试集 {_pct(acc)}，两者很接近——"
            "说明不是记得太多，而是模型根本没能力分开这些数据（或者特征里没有足够信息）。",
            _advice_for_underfit(spec),
            action=_underfit_action(spec, ctx["params"]),
        ))

    if acc >= 0.995:
        out.append(_diag(
            "perfect_score", "info", "接近满分，反而要警惕",
            f"测试集准确率 {_pct(acc)}。真实数据几乎不会这么干净：要么数据太简单、"
            "要么存在数据泄漏（某一列其实直接编码了答案），要么测试集太小碰巧全对。",
            "检查特征里有没有“编号/ID/结果”这类列；换一个随机种子或换一份数据复验。",
        ))

    if n_test < 30:
        out.append(_diag(
            "small_test", "warn", "测试集太小，数字不稳定",
            f"测试集只有 {n_test} 条样本。每错 1 条，准确率就变化 {100 / max(n_test, 1):.1f} 个百分点，"
            "这个分数很可能只是运气。",
            "把训练/测试比例调到 0.3 以上，或直接看交叉验证的均值和标准差。",
        ))

    supports = m.get("class_support") or []
    if supports and min(supports) > 0 and max(supports) / min(supports) > 3:
        out.append(_diag(
            "class_imbalance", "warn", "类别不平衡：准确率会被多数类“撑”起来",
            f"测试集里最多的一类有 {max(supports)} 条，最少的一类只有 {min(supports)} 条"
            f"（比例 {max(supports) / min(supports):.1f}:1）。全猜多数类的基线就是 {_pct(base)}，"
            f"当前 {_pct(acc)} 只比它高 {(acc - base) * 100:.1f} 个百分点。",
            "改看宏平均 F1、少数类的召回率与 PR 曲线；在参数里把「类别权重」设为自动平衡。",
            action=_action(spec, "class_weight", "balanced", "把「类别权重」设为自动平衡后重跑"),
        ))

    if ctx["n_train"] < 10 * ctx["n_features"]:
        out.append(_diag(
            "few_samples_per_feature", "warn", "样本相对特征太少",
            f"训练样本 {ctx['n_train']} 条，特征维度 {ctx['n_features']} 维。"
            "维度越高，样本在空间里越稀疏，模型越容易“碰巧”分开训练集。",
            "降维（PCA）、做特征选择，或补充更多样本。",
        ))

    if ctx.get("constant_features"):
        names = "、".join(ctx["constant_features"][:5])
        out.append(_diag(
            "constant_feature", "info", "存在常量特征",
            f"特征「{names}」在数据里几乎不变，提供不了区分信息，只会增加维度。",
            "在数据页取消勾选这些列。",
        ))

    if ctx.get("high_cardinality"):
        names = "、".join(ctx["high_cardinality"][:5])
        out.append(_diag(
            "high_cardinality", "info", "高基数类别特征",
            f"特征「{names}」取值很多，独热编码后会展开成大量列，容易过拟合且训练变慢。",
            "考虑合并稀有类别、做目标编码，或直接删掉。",
        ))

    cv_std = ctx.get("cv_std")
    if cv_std is not None and cv_std > 0.08:
        out.append(_diag(
            "cv_unstable", "warn", "交叉验证波动大",
            f"{ctx['cv']} 折交叉验证的标准差是 {_pct(cv_std)}，说明模型对“哪几条样本被分到哪一折”很敏感。"
            "此时单次测试集分数参考价值有限。",
            "换几个随机种子复验；如果波动始终很大，通常是数据量不足或存在异常样本。",
        ))

    imp = ctx.get("importance") or []
    if imp:
        total = sum(abs(v) for _, v in imp)
        top_name, top_val = max(imp, key=lambda kv: abs(kv[1]))
        share = abs(top_val) / total if total > 0 else 0
        if share > 0.8 and len(imp) > 1:
            out.append(_diag(
                "importance_concentrated", "info", "模型几乎只靠一个特征",
                f"「{top_name}」单独贡献了 {_pct(share)} 的重要性，其余特征加起来才不到两成。",
                "确认这个特征在真实预测场景中确实可用（不是事后才知道的信息）；否则模型不可部署。",
            ))
        suspicious = [n for n, _ in imp if _looks_like_id(n)]
        if suspicious and share > 0.5:
            out.append(_diag(
                "leakage_suspect", "warn", "疑似数据泄漏",
                f"重要性最高的特征「{suspicious[0]}」名字像编号/代理变量，却贡献了大部分判别力。"
                "这通常意味着它偷偷携带了答案信息（例如按标签排序生成）。",
                "删掉这一列重新训练，看分数是否大幅下降——大幅下降就说明之前的成绩是假的。",
            ))

    k = ctx["params"].get("n_neighbors")
    if spec.id == "knn" and k:
        if int(k) == 1:
            out.append(_diag(
                "k_too_small", "info", "k=1 的极端情况",
                "1-NN 永远把训练样本自己当最近邻，所以训练集准确率必然是 100%。这是过拟合的极端形式。",
                "把 k 调到 5–15 对比边界形状与测试分数。",
                action=_action(spec, "n_neighbors", 5),
            ))
        elif ctx["n_train"] and int(k) > (ctx["n_train"] ** 0.5):
            out.append(_diag(
                "k_too_large", "info", "k 偏大",
                f"k={k} 已经超过训练样本数的平方根（{ctx['n_train'] ** 0.5:.0f}）。邻居太多会让边界过度平滑，"
                "少数类容易被多数类淹没。",
                "把 k 调小到 √n 以内再对比。",
                action=_action(spec, "n_neighbors", max(3, int(int(k) // 2))),
            ))

    if spec.id in ("decision_tree", "tree_reg") and not ctx["params"].get("max_depth"):
        out.append(_diag(
            "tree_unlimited", "info", "树没有限制深度",
            "不限制深度时，树会一直分到每个叶子只剩极少样本，训练集可以做到几乎零误差——"
            "这正是过拟合的温床。",
            "设置「最大深度」为 3–6 作为起点，再逐步增加。",
            action=_action(spec, "max_depth", 4),
        ))

    if acc < 0.7 and (acc - base) < 0.1:
        out.append(_diag(
            "weak_signal", "info", "模型没有学到有效信号",
            f"准确率 {_pct(acc)} 只比“全猜多数类”的 {_pct(base)} 高不到 10 个百分点，"
            "说明这些特征与标签的关系很弱，或者关系是非线性的。",
            "先看特征与标签的相关性；再换一个非线性模型（树/随机森林/RBF 核 SVM）对照。",
        ))

    if acc - base >= 0.2 and acc >= 0.8:
        out.append(_diag(
            "beats_baseline", "good", "模型明显学到了东西",
            f"准确率 {_pct(acc)}，比“全猜多数类”的基线 {_pct(base)} 高 {(acc - base) * 100:.1f} 个百分点，"
            "说明这些特征确实携带了区分信息。",
            "接下来可以换一个算法做对照，看边界形状与错误类型是否变化。",
        ))

    info = ctx.get("model") or {}
    depth = info.get("depth")
    if depth and depth >= 8:
        out.append(_diag(
            "deep_tree", "info", "树长得比较深",
            f"这棵树实际深度 {depth} 层、{info.get('leaves')} 个叶子。层数越多，模型越能记住训练集的细节，"
            "也越难用一句话解释。",
            "先限制最大深度（3–6 层）或提高叶子最小样本数，再看验证曲线选一个合适的深度。",
        ))
    n_support = info.get("n_support")
    if n_support is not None and ctx["n_train"]:
        ratio = n_support / max(ctx["n_train"], 1)
        if ratio > 0.5:
            out.append(_diag(
                "many_support_vectors", "info", "支持向量占比很高",
                f"训练集 {ctx['n_train']} 条里有 {n_support} 条成为支持向量（{_pct(ratio)}）。"
                "支持向量越多，说明两类样本重叠越严重，边界几乎由所有样本共同决定。",
                "检查是否有噪声标签或特征不足；也可以放宽 C，让间隔更宽。",
            ))
    brier = m.get("brier")
    if brier is not None and brier > 0.2:
        out.append(_diag(
            "poor_calibration", "warn", "概率不太可信",
            f"Brier 分数 {_num(brier)}（越小越好）。模型给出的“概率”与实际命中率偏差较大，"
            "直接拿 0.8 当“80% 把握”会误导决策。",
            "看「概率校准曲线」：如果偏离对角线，考虑用校准后的模型，或只把输出当作排序分数。",
        ))
    topk = m.get("top_k") or {}
    if topk.get("value") is not None and (topk["value"] - acc) > 0.05:
        out.append(_diag(
            "topk_gap", "info", "正确答案常排在第 2、3 位",
            f"Top-{topk['k']} 准确率 {_pct(topk['value'])}，比 Top-1 的 {_pct(acc)} 高 "
            f"{(topk['value'] - acc) * 100:.1f} 个百分点。说明模型经常“差一点选中”。",
            "如果业务允许给多个候选（如推荐、辅助诊断），Top-k 比 Top-1 更有价值；否则要补特征区分这几类。",
        ))
    return out


# ---------------------------------------------------------------- 回归规则

def _regression_rules(ctx: dict[str, Any]) -> list[dict]:
    m = ctx["metrics"]
    spec: AlgorithmSpec = ctx["spec"]
    out: list[dict] = []
    r2 = m.get("r2")
    train = m.get("train_score")
    n_test = m.get("n_test", 0)

    if r2 is not None and r2 < 0:
        out.append(_diag(
            "worse_than_mean", "error", "比“直接猜平均值”还差",
            f"测试集 R² = {_num(r2)}，是负数：模型的预测误差比“所有样本都猜训练集均值”还大。"
            "这通常说明模型严重过拟合，或者特征与目标的关系被错误假设了。",
            "先退回最简单的模型（线性回归）看基线；检查是否把目标列误当成了特征。",
        ))
    elif r2 is not None and r2 < 0.3:
        out.append(_diag(
            "weak_fit", "warn", "解释力很弱",
            f"测试集 R² = {_num(r2)}，只解释了目标值约 {_pct(max(r2, 0))} 的波动。"
            "剩下的大部分变化来自模型没看到的因素。",
            _advice_for_underfit(spec),
        ))

    if train is not None and r2 is not None:
        gap = train - r2
        if gap > 0.15:
            out.append(_diag(
                "overfit_gap", "warn", "过拟合：训练集拟合得远好于测试集",
                f"训练集 R² = {_num(train)}，测试集 R² = {_num(r2)}，相差 {gap:.3f}。"
                "模型把训练样本的随机波动也拟合进去了。",
                _advice_for_overfit(spec),
            ))
        if train < 0.4 and gap < 0.05:
            out.append(_diag(
                "underfit", "warn", "欠拟合",
                f"训练集 R² 只有 {_num(train)}，测试集 {_num(r2)}，二者接近但都很低。"
                "模型容量不足，或者特征与目标本来就不是这种关系。",
                _advice_for_underfit(spec),
            ))

    if n_test < 30:
        out.append(_diag(
            "small_test", "warn", "测试集太小",
            f"测试集只有 {n_test} 条，R² / MAE 都会剧烈波动。",
            "增大测试比例，或看交叉验证的均值与标准差。",
        ))

    mape = m.get("mape")
    if mape is not None and mape > 0.5:
        out.append(_diag(
            "mape_large", "info", "相对误差偏大",
            f"MAPE = {_pct(mape)}：平均而言预测值偏离真实值半个身位以上。"
            "如果目标值里有接近 0 的样本，MAPE 会被放大，需谨慎解读。",
            "结合 MAE（同量纲）一起看；必要时对目标做对数变换。",
        ))

    skew = m.get("residual_skew")
    if skew is not None and abs(skew) > 1:
        out.append(_diag(
            "residual_skew", "info", "残差分布不对称",
            f"残差偏度 {skew:.2f}，误差明显偏向一侧：模型在某些区间系统性高估或低估。",
            "看「残差 vs 预测值」图定位区间；考虑对目标做变换或加入非线性项。",
        ))

    if ctx["n_train"] < 10 * ctx["n_features"]:
        out.append(_diag(
            "few_samples_per_feature", "warn", "样本相对特征太少",
            f"训练样本 {ctx['n_train']} 条、特征 {ctx['n_features']} 维，估计的系数会很不稳定。",
            "降维、做特征选择，或改用带正则的岭回归/Lasso。",
        ))

    cv_std = ctx.get("cv_std")
    if cv_std is not None and cv_std > 0.1:
        out.append(_diag(
            "cv_unstable", "warn", "交叉验证波动大",
            f"交叉验证 R² 的标准差 {cv_std:.3f}，结果很依赖具体划分。",
            "换随机种子复验；补充数据量。",
        ))

    if spec.id in ("linear", "ridge", "lasso") and r2 is not None and r2 < 0.5:
        out.append(_diag(
            "linear_misspec", "info", "线性假设可能不成立",
            "线性模型只能表达“特征乘以系数再相加”。如果真实关系有曲线、阈值或交互，它永远拟合不好。",
            "用回归树/随机森林对照一次；若树模型明显更好，说明存在非线性。",
        ))
    if r2 is not None and r2 >= 0.6:
        out.append(_diag(
            "explains_well", "good", "模型解释了大部分波动",
            f"测试集 R² = {_num(r2)}，目标值约 {_pct(r2)} 的变化能被这些特征解释。",
            "检查残差图是否还有结构；如果有，说明还能再加特征或换模型。",
        ))
    me, rmse = m.get("max_error"), m.get("rmse")
    if me is not None and rmse and me > 3 * rmse:
        out.append(_diag(
            "outlier_error", "info", "个别样本错得很离谱",
            f"最大误差 {_num(me)}，是 RMSE（{_num(rmse)}）的 {me / rmse:.1f} 倍。少数异常样本可能主导了训练。",
            "回查这几个样本是否录入错误；必要时用稳健损失（Huber）或先剔除异常值。",
        ))
    return out


# ---------------------------------------------------------------- 聚类 / 降维

def _clustering_rules(ctx: dict[str, Any]) -> list[dict]:
    m = ctx["metrics"]
    spec = ctx["spec"]
    out: list[dict] = []
    sil = m.get("silhouette")
    n = m.get("n_samples", 0)
    k = m.get("n_clusters", 0)

    if sil is not None:
        if sil < 0.15:
            out.append(_diag(
                "silhouette_very_low", "warn", "几乎没有簇结构",
                f"轮廓系数 {sil:.3f}，接近 0 甚至为负：样本到其他簇的距离和到自己簇的距离差不多，"
                "说明这份数据里不存在“分得很开”的团。",
                "换 DBSCAN 试试密度聚类；或先做 PCA 看二维投影是否本来就连成一片。",
            ))
        elif sil < 0.3:
            out.append(_diag(
                "silhouette_low", "info", "簇结构偏弱",
                f"轮廓系数 {sil:.3f}，簇之间边界模糊，部分样本处在“两簇之间”。",
                "调整 k 或 eps；也可以结合业务含义判断这种“模糊”是否合理。",
            ))
        elif sil > 0.6:
            out.append(_diag(
                "silhouette_good", "good", "簇结构清晰",
                f"轮廓系数 {sil:.3f}，簇内紧、簇间远，当前划分比较可信。",
                "继续看各簇的样本量是否均衡，以及簇的均值在业务上是否可解释。",
            ))

    if spec.id == "dbscan":
        noise = m.get("noise_ratio") or 0
        if noise > 0.5:
            out.append(_diag(
                "dbscan_all_noise", "warn", "一半以上的点被判为噪声",
                f"噪声比例 {_pct(noise)}。说明 eps 太小或 min_samples 太大，密度阈值没达到。",
                "把 eps 调大（或 min_samples 调小）再试，观察噪声比例降到 10% 左右。",
                action=_action(spec, "eps", float(ctx["params"].get("eps", 0.5)) * 1.5),
            ))
        if k <= 1 and noise < 0.5:
            out.append(_diag(
                "dbscan_one_cluster", "info", "只形成一个簇",
                "所有核心点都连成了一片，说明 eps 相对于数据密度偏大。",
                "减小 eps 让簇分开，或先标准化数据（本平台已按设置处理）。",
            ))

    if k and n and n / max(k, 1) < 5:
        out.append(_diag(
            "small_cluster", "warn", "平均每簇样本太少",
            f"{n} 个样本分成 {k} 簇，平均每簇只有 {n / k:.1f} 个点。簇的均值、轮廓系数都会很不稳定。",
            "减少簇数，或补充样本。",
        ))
    if spec.id == "kmeans" and k:
        out.append(_diag(
            "kmeans_elbow_hint", "info", "k 是你选的，不是数据告诉你的",
            f"K-Means 一定会把数据切成 {k} 簇——哪怕数据本来没有簇。",
            "看下方「k 的选择」图：肘部拐点与轮廓系数峰值通常比主观选择更可靠。",
        ))
    return out


def _reduction_rules(ctx: dict[str, Any]) -> list[dict]:
    m = ctx["metrics"]
    spec = ctx["spec"]
    out: list[dict] = []
    total = m.get("total_explained")
    if spec.id == "pca" and total is not None:
        if total < 0.6:
            out.append(_diag(
                "pca_low_variance", "info", "二维投影丢掉了大部分信息",
                f"前两个主成分只解释了 {_pct(total)} 的方差，剩下 {_pct(1 - total)} 的信息在图上完全看不到。"
                "图上的“重叠”未必代表高维空间里也重叠。",
                "增加主成分个数看累计曲线；或换用 t-SNE 观察局部邻居结构。",
            ))
        elif total > 0.85:
            out.append(_diag(
                "pca_good", "good", "二维投影保留了大部分信息",
                f"前两个主成分解释了 {_pct(total)} 的方差，这张图可以比较放心地代表整体结构。",
                "继续看不同类别在图上是否分离。",
            ))
    trust = m.get("trustworthiness")
    if spec.id == "tsne" and trust is not None and trust < 0.85:
        out.append(_diag(
            "tsne_low_trust", "warn", "邻居关系保持得不够好",
            f"信任度 {trust:.3f}：在二维图里互为邻居的样本，在高维空间里未必真的近。",
            "调大迭代次数或调整困惑度；结论以“局部聚集”为准，不要解读簇间距离。",
        ))
    if spec.id == "tsne":
        out.append(_diag(
            "tsne_distance_warning", "info", "t-SNE 的簇间距离没有意义",
            "t-SNE 只优化“邻居概率”，会随意拉伸空白区域。两个簇离得远，不代表它们在原始空间里也远；"
            "簇的大小同样不可解读。",
            "只把它当作“局部结构示意图”，定量结论回到 PCA 或原始指标。",
        ))
    return out


# ---------------------------------------------------------------- 汇总

def _headline(task: str, diags: list[dict], m: dict) -> str:
    levels = {d["level"] for d in diags}
    if "error" in levels:
        return "这次结果不可用，需要先修正问题"
    if task == "classification":
        acc = m.get("accuracy") or 0
        if m.get("overfit_gap") is None and "warn" in levels:
            return "模型可用，但存在需要注意的问题"
        if acc >= 0.9 and "warn" not in levels:
            return "模型表现很好，且结果比较可信"
        if acc >= 0.7:
            return "模型基本可用" + ("，但存在过拟合迹象" if "slight_overfit" in {d["id"] for d in diags} else "")
        return "模型效果有限，问题可能出在特征或数据上"
    if task == "regression":
        r2 = m.get("r2")
        if r2 is None:
            return "训练完成"
        if r2 >= 0.8:
            return "拟合效果很好" + ("，但需确认没有过拟合" if "warn" in levels else "")
        if r2 >= 0.5:
            return "模型有一定解释力"
        return "模型解释力较弱"
    if task == "clustering":
        sil = m.get("silhouette")
        if sil is None:
            return "聚类完成"
        if sil >= 0.5:
            return "簇结构清晰"
        if sil >= 0.25:
            return "簇结构一般，需要谨慎解读"
        return "数据里可能本来就没有明显的簇"
    return "降维完成"


def _summary(ctx: dict[str, Any], diags: list[dict]) -> str:
    m = ctx["metrics"]
    spec: AlgorithmSpec = ctx["spec"]
    name = ctx["algorithm_name"]
    ds = ctx["dataset_name"]
    task = ctx["task"]

    if task == "classification":
        parts = [
            f"在「{ds}」上，{name} 用 {ctx['n_train']} 条样本训练，在 {m.get('n_test')} 条测试样本上准确率 "
            f"{_pct(m.get('accuracy'))}。"
        ]
        base = m.get("baseline_accuracy")
        if base is not None:
            diff = (m.get("accuracy") or 0) - base
            parts.append(
                f"作为参照，“全猜最多数类”的基线是 {_pct(base)}，模型比它高 {diff * 100:.1f} 个百分点。"
            )
        parts.append(
            f"训练集 {_pct(m.get('train_score'))}，{ctx['cv']} 折交叉验证 "
            f"{_pct(ctx.get('cv_mean'))} ± {_pct(ctx.get('cv_std'))}。"
        )
        return "".join(parts)

    if task == "regression":
        parts = [
            f"在「{ds}」上，{name} 的测试集 R² 为 {_num(m.get('r2'))}，"
            f"平均绝对误差 MAE {_num(m.get('mae'))}，均方根误差 RMSE {_num(m.get('rmse'))}。"
        ]
        r2 = m.get("r2")
        if r2 is not None:
            parts.append(
                f"R² 的含义是：模型解释了目标值约 {_pct(max(r2, 0))} 的波动；"
                f"R²=0 相当于直接猜平均值，负值则比猜平均值还差。"
            )
        parts.append(f"训练集 R² {_num(m.get('train_score'))}，交叉验证 {_num(ctx.get('cv_mean'))} ± {_num(ctx.get('cv_std'))}。")
        return "".join(parts)

    if task == "clustering":
        sil = m.get("silhouette")
        return (
            f"在「{ds}」的 {m.get('n_samples')} 条样本上，{name} 分出了 {m.get('n_clusters')} 个簇"
            + (f"，轮廓系数 {sil:.3f}（越接近 1 越好，0 附近表示簇之间没有明显边界）" if sil is not None else "")
            + f"。各簇样本量："
            + "、".join(f"{k} {v} 个" for k, v in (m.get("sizes") or {}).items())
            + "。"
        )

    total = m.get("total_explained")
    if total is not None:
        return (
            f"在「{ds}」的 {ctx['n_samples']} 条样本、{ctx['n_features']} 维特征上，{name} 把数据压缩到 "
            f"{m.get('n_components')} 维，保留了 {_pct(total)} 的方差。"
        )
    return f"在「{ds}」上完成 {name} 降维，得到 {m.get('n_components')} 维表示。"


def _sections(ctx: dict[str, Any], diags: list[dict], metric_notes: list[dict]) -> list[dict]:
    m = ctx["metrics"]
    task = ctx["task"]
    sections: list[dict] = []

    intro = []
    for note in metric_notes[:4]:
        intro.append(f"**{note['label']}**：{note['text']}")
    if intro:
        sections.append({"title": "这些数字怎么读", "body": "\n\n".join(intro)})

    warns = [d for d in diags if d["level"] in ("warn", "error")]
    goods = [d for d in diags if d["level"] == "good"]
    if warns:
        body = "\n\n".join(f"- **{d['title']}**：{d['detail']}" for d in warns)
        sections.append({"title": "这个结果可信吗", "body": body})
    elif goods:
        body = "\n\n".join(f"- **{d['title']}**：{d['detail']}" for d in goods)
        sections.append({"title": "这个结果可信吗", "body": body})
    else:
        sections.append({
            "title": "这个结果可信吗",
            "body": "没有触发明显的风险规则，结果在统计上可以接受。但这不代表模型在真实场景一定有效："
                    "请确认测试集与训练集来自同一分布，且特征在预测时真的能拿到。",
        })

    imp = ctx.get("importance") or []
    if imp:
        top = sorted(imp, key=lambda kv: abs(kv[1]), reverse=True)[:5]
        lines = [f"- {n}：{v:+.3f}" for n, v in top]
        sections.append({
            "title": "模型在依赖什么",
            "body": "重要性最高的特征：\n\n" + "\n".join(lines) +
                    "\n\n重要不等于因果。模型只是发现这些特征有助于降低误差；"
                    "它们是否真的驱动了结果，需要领域知识判断。",
        })

    info = ctx.get("model") or {}
    if info:
        bits = [f"- 估计器：{info.get('estimator')}"]
        if info.get("n_features_in"):
            bits.append(f"- 输入特征数：{info['n_features_in']}")
        if info.get("n_iter") is not None:
            bits.append(f"- 优化迭代次数：{info['n_iter']}（达到上限说明可能还没收敛）")
        if info.get("depth") is not None:
            bits.append(f"- 树深度：{info['depth']}，叶子数：{info.get('leaves')}")
        if info.get("n_support") is not None:
            bits.append(f"- 支持向量总数：{info['n_support']}")
        if info.get("inertia") is not None:
            bits.append(f"- 簇内平方和：{info['inertia']}")
        if info.get("n_components") is not None:
            bits.append(f"- 输出维度：{info['n_components']}")
        sections.append({
            "title": "模型内部长什么样",
            "body": "这次训练得到的模型结构：\n\n" + "\n".join(bits) +
                    "\n\n模型内部信息用来判断“它有多复杂、是否收敛、能不能解释”。"
                    "复杂度越高，越需要看诊断区的过拟合与验证曲线。",
        })
    return sections


def _metric_notes(task: str, m: dict) -> list[dict]:
    notes: list[dict] = []
    if task == "classification":
        notes.append({"key": "accuracy", "label": "准确率",
                      "text": f"{_pct(m.get('accuracy'))}，即每 100 个样本判对约 {round((m.get('accuracy') or 0) * 100)} 个。"})
        if m.get("balanced_accuracy") is not None:
            notes.append({"key": "balanced_accuracy", "label": "平衡准确率",
                          "text": f"{_pct(m.get('balanced_accuracy'))}。先按类别分别算召回率再平均，"
                                  "少数类不再被多数类淹没。"})
        if m.get("f1_macro") is not None:
            notes.append({"key": "f1_macro", "label": "宏平均 F1",
                          "text": f"{_num(m.get('f1_macro'))}。精确率与召回率的调和平均，对每个类别一视同仁。"})
        if m.get("roc_auc") is not None:
            notes.append({"key": "roc_auc", "label": "ROC AUC",
                          "text": f"{_num(m.get('roc_auc'))}。随机取一个正例和一个负例，模型给正例更高分的概率。"})
        if m.get("cohen_kappa") is not None:
            notes.append({"key": "cohen_kappa", "label": "Cohen's κ",
                          "text": f"{_num(m.get('cohen_kappa'))}。扣除“碰巧猜对”之后的一致性，"
                                  "0 等于随机，1 等于完美；比准确率更严格。"})
        if m.get("mcc") is not None:
            notes.append({"key": "mcc", "label": "MCC",
                          "text": f"{_num(m.get('mcc'))}。同时考虑四格混淆矩阵的相关系数，"
                                  "类别不平衡时比 F1 更稳，−1 到 1。"})
        if m.get("brier") is not None:
            notes.append({"key": "brier", "label": "Brier",
                          "text": f"{_num(m.get('brier'))}。概率预测的均方误差，越小越好；"
                                  "只有二分类且模型输出真实概率时才计算。"})
        topk = m.get("top_k") or {}
        if topk.get("value") is not None:
            notes.append({"key": "top_k", "label": f"Top-{topk['k']} 准确率",
                          "text": f"{_pct(topk['value'])}。真实类别出现在概率最高的 {topk['k']} 个候选里的比例。"})
    elif task == "regression":
        notes.append({"key": "r2", "label": "R²",
                      "text": f"{_num(m.get('r2'))}。1 表示完美，0 表示和“永远预测平均值”一样。"})
        notes.append({"key": "mae", "label": "MAE",
                      "text": f"{_num(m.get('mae'))}。预测值与真实值平均相差这么多（与目标同量纲）。"})
        notes.append({"key": "rmse", "label": "RMSE",
                      "text": f"{_num(m.get('rmse'))}。对大误差更敏感；RMSE 明显大于 MAE 说明存在少数大错样本。"})
        if m.get("medae") is not None:
            notes.append({"key": "medae", "label": "MedAE",
                          "text": f"{_num(m.get('medae'))}。误差的中位数，不受极端样本影响。"})
        if m.get("max_error") is not None:
            notes.append({"key": "max_error", "label": "最大误差",
                          "text": f"{_num(m.get('max_error'))}。最坏的那个样本错了这么多，"
                                  "适合判断“能不能上线”。"})
    elif task == "clustering":
        if m.get("silhouette") is not None:
            notes.append({"key": "silhouette", "label": "轮廓系数",
                          "text": f"{m['silhouette']:.3f}。<0.25 弱，0.25–0.5 一般，>0.5 清晰。"})
        if m.get("davies_bouldin") is not None:
            notes.append({"key": "davies_bouldin", "label": "Davies-Bouldin",
                          "text": f"{m['davies_bouldin']:.3f}。越小越好，衡量簇间相似度。"})
    else:
        if m.get("total_explained") is not None:
            notes.append({"key": "total_explained", "label": "累计解释方差",
                          "text": f"{_pct(m.get('total_explained'))}。前几个成分保留了多少原始信息。"})
    return notes


def build_explanation(ctx: dict[str, Any]) -> dict[str, Any]:
    task = ctx["task"]
    if task == "classification":
        diags = _classification_rules(ctx)
    elif task == "regression":
        diags = _regression_rules(ctx)
    elif task == "clustering":
        diags = _clustering_rules(ctx)
    else:
        diags = _reduction_rules(ctx)

    diags.sort(key=lambda d: SEVERITY.get(d["level"], 9))
    m = ctx["metrics"]
    metric_notes = _metric_notes(task, m)
    headline = _headline(task, diags, m)
    summary = _summary(ctx, diags)

    param_notes = []
    for p in ctx["spec"].params:
        val = ctx["params"].get(p.key)
        if val is None and not p.nullable:
            continue
        if not p.effect:
            continue
        display = "不限制" if val is None else val
        param_notes.append({"key": p.key, "label": p.label, "value": str(display), "text": p.effect})

    next_steps: list[str] = []
    for d in diags:
        if d["level"] in ("warn", "error") and d["advice"] not in next_steps:
            next_steps.append(d["advice"])
    if not next_steps:
        next_steps = [
            "换一个算法做对照（比如树模型 ↔ 线性模型），观察分数与边界形状的变化。",
            "改变随机种子或测试集比例，确认结果稳定。",
            "回到数据页，检查是否有更有信息量的特征可以加入。",
        ]
    next_steps.append("用「智能助手」追问：把你的疑问直接问出来，它会结合这次实验的数字回答。")

    return {
        "headline": headline,
        "summary": summary,
        "sections": _sections(ctx, diags, metric_notes),
        "diagnostics": diags,
        "metric_notes": metric_notes,
        "param_notes": param_notes[:8],
        "next_steps": next_steps[:6],
    }
