"""智能体：在线大模型（OpenAI 兼容）+ 离线知识库兜底。

设计要点：
- 检索：BM25（中文按 bigram）+ 名称/别名/当前算法加权；
- 上下文：实验摘要（数字严格可信）+ 命中的知识卡（原理锚点）；
- 边界：实验数字禁止编造；算法原理允许模型补充，但超出卡片要标注“拓展”；
- 模式：普通问答 / 系统讲解 / 出题自测 / 算法对比。
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter
from typing import Any, AsyncIterator

import httpx

from . import settings, storage
from .knowledge import KNOWLEDGE

SYSTEM_PROMPT = """你是「ML Studio」的机器学习助教，面向本科生。

必须遵守：
1. 实验/优化数字（准确率、参数、路径长度、诊断、样本量等）必须严格来自「上下文」，禁止改写或编造。
2. 算法原理可以使用你的通用知识，但必须与「知识卡片」一致；卡片没覆盖的细节，用“拓展：”开头再讲。
3. 不确定就直说不确定；不要编造论文、作者或具体数字。
4. 普通问答控制在 300 字以内；系统讲解/对比模式可到 700 字。先给结论，再给理由。
5. 学生问“为什么”时给机制，并配一个具体例子；问“怎么改”时给参数名与建议范围。
6. 默认不贴代码，用中文，少公式，多类比。"""

MODE_PROMPTS = {
    "lesson": (
        "【教学模式：系统讲解】请按 7 段输出，可用小标题："
        "① 一句话直觉 ② 它怎么一步步工作 ③ 关键公式或关键量（逐个解释符号）"
        "④ 参数如何影响结果 ⑤ 常见误区 ⑥ 一个带具体数字的小例子 ⑦ 2 道自测题（先不给答案）。"
    ),
    "quiz": (
        "【教学模式：出题自测】出 3 道由浅入深的题，覆盖原理、参数、结果诊断。"
        "只出题、不给答案，等学生回答后再判分并讲解。"
    ),
    "compare": (
        "【教学模式：算法对比】用表格对比：目标、核心假设、决策边界形状、偏差方差倾向、训练成本、适用场景；"
        "最后用一句话给选择建议。对比对象见下方“对比目标”。"
    ),
    "socratic": (
        "【教学模式：苏格拉底式】一次只问一个问题，先问学生“你觉得会怎样/为什么”，"
        "等学生回答后再追问或纠正；不要一上来给完整答案；每轮最多 2 句话 + 1 个问题。"
    ),
    "chat": "",
}

ACTION_PROMPT = (
    "【操作协议】如果学生明确要求修改参数并重新运行，且当前有实验上下文，"
    "在回答最后单独一行输出一个 JSON（不要放进代码块）："
    '{"action":"rerun","params":{"参数名":值},"reason":"一句话说明"}。'
    "参数名必须是当前算法的合法参数，值要在允许范围内；不确定时不要输出 JSON。"
)

LEVEL_PROMPTS = {
    "beginner": "【学生水平：入门】多用生活类比，公式最多一行，术语首次出现要解释。",
    "advanced": "【学生水平：进阶】可以给推导思路、假设条件与失败情形，术语不必展开。",
}

ALIASES: dict[str, str] = {
    "gamma": "svm", "核函数": "svm", "rbf": "svm", "支持向量": "svm", "间隔": "svm",
    "k 值": "knn", "k值": "knn", "邻居": "knn", "近邻": "knn",
    "k-means": "kmeans", "kmeans": "kmeans", "k 均值": "kmeans", "k均值": "kmeans", "簇数": "kmeans",
    "随机森林": "random_forest", "逻辑回归": "logistic", "决策树": "decision_tree",
    "主成分分析": "pca", "支持向量机": "svm", "朴素贝叶斯": "naive_bayes",
    "max_depth": "decision_tree", "剪枝": "decision_tree", "信息增益": "decision_tree", "基尼": "decision_tree",
    "sigmoid": "logistic", "几率": "logistic", "逻辑回归": "logistic",
    "最小二乘": "linear_regression", "残差": "linear_regression",
    "套索": "lasso", "l1": "lasso",
    "轮廓": "kmeans", "inertia": "kmeans", "肘部": "kmeans",
    "eps": "dbscan", "密度": "dbscan", "噪声点": "dbscan",
    "困惑度": "tsne", "perplexity": "tsne",
    "主成分": "pca", "解释方差": "pca",
    "层次": "agglomerative", "树状图": "agglomerative",
    "熵": "decision_tree", "偏差": "bias_variance", "方差": "bias_variance",
    "不平衡": "imbalance", "泄漏": "leakage", "校准": "calibration",
    "交叉验证": "cv", "标准化": "scaling", "特征重要性": "feature_importance",
    "准确率": "metrics", "精确率": "metrics", "召回率": "metrics", "f1": "metrics",
    "auc": "metrics", "kappa": "metrics", "mcc": "metrics", "指标": "metrics",
}


class AgentError(RuntimeError):
    pass


# ---------------------------------------------------------------- 检索

def _tokenize(text: str) -> list[str]:
    text = (text or "").lower()
    words = re.findall(r"[a-z][a-z0-9_\-]+", text)
    grams: list[str] = []
    for seg in re.findall(r"[\u4e00-\u9fa5]+", text):
        if len(seg) == 1:
            grams.append(seg)
        else:
            grams.extend(seg[i:i + 2] for i in range(len(seg) - 1))
    return words + grams


def _card_text(card: dict[str, Any]) -> str:
    parts = [
        card.get("name", ""), card.get("tagline", ""), card.get("intuition", ""),
        " ".join(card.get("steps") or []), card.get("formula", ""),
        " ".join(card.get("pitfalls") or []), " ".join(card.get("when_to_use") or []),
        " ".join(f"{p['name']} {p['meaning']}" for p in card.get("params") or []),
        " ".join(f"{q['q']} {q['a']}" for q in card.get("quiz") or []),
    ]
    return " ".join(str(p) for p in parts if p)


_CORPUS: list[tuple[dict[str, Any], Counter, int]] = []
for _card in KNOWLEDGE.values():
    _toks = _tokenize(_card_text(_card))
    _CORPUS.append((_card, Counter(_toks), len(_toks)))

_DF: Counter = Counter()
for _c, _tf, _dl in _CORPUS:
    _DF.update(_tf.keys())
_N = len(_CORPUS)
_AVG = sum(dl for _, _, dl in _CORPUS) / max(_N, 1)
_IDF = {t: math.log(1 + (_N - df + 0.5) / (df + 0.5)) for t, df in _DF.items()}


def _bm25(query: str) -> dict[str, float]:
    q = list(set(_tokenize(query)))
    out: dict[str, float] = {}
    for card, tf, dl in _CORPUS:
        s = 0.0
        for t in q:
            if t not in tf:
                continue
            idf = _IDF.get(t, 0.0)
            s += idf * (tf[t] * 2.2) / (tf[t] + 1.2 * (0.25 + 0.75 * dl / max(_AVG, 1)))
        out[card["id"]] = s
    return out


def _resolve_card(name_or_id: str | None) -> dict[str, Any] | None:
    if not name_or_id:
        return None
    raw = name_or_id.strip().lower()
    for card in KNOWLEDGE.values():
        if card["id"] == raw or card["name"].lower() == raw:
            return card
    for card in KNOWLEDGE.values():
        if raw and (raw in card["name"].lower() or raw in card["id"]):
            return card
    return None


def _retrieve(message: str, run: dict[str, Any] | None = None, top: int = 3,
              boost_id: str | None = None) -> list[dict[str, Any]]:
    text = (message or "").lower()
    scores = _bm25(message)
    for card in KNOWLEDGE.values():
        s = scores.get(card["id"], 0.0)
        name = str(card["name"]).lower()
        direct = False
        if name and name in text:
            direct = True
        if card["id"] in text:
            direct = True
        for alias, cid in ALIASES.items():
            if alias in text and cid == card["id"]:
                direct = True
        if direct:
            s = max(s, 25.0) + 8.0
        scores[card["id"]] = s
    if run:
        kid = (run.get("algorithm") or {}).get("knowledge_id")
        if kid:
            scores[kid] = scores.get(kid, 0.0) + 12.0
    if boost_id and boost_id in KNOWLEDGE:
        scores[boost_id] = scores.get(boost_id, 0.0) + 12.0
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [KNOWLEDGE[k] for k, v in ranked[:top] if v > 0.4 and k in KNOWLEDGE]


def _card_context(cards: list[dict[str, Any]]) -> str:
    parts = []
    for c in cards:
        steps = "；".join(c.get("steps") or [])
        pitfalls = "；".join(c.get("pitfalls") or [])
        params = "；".join(f"{p['name']}={p['meaning']}" for p in (c.get("params") or [])[:4])
        parts.append(
            f"【知识卡：{c['name']}】\n直觉：{c.get('intuition', '')}\n步骤：{steps}"
            + (f"\n公式：{c['formula']}" if c.get("formula") else "")
            + (f"\n参数：{params}" if params else "")
            + f"\n误区：{pitfalls}\n适用：{'；'.join(c.get('when_to_use') or [])}"
        )
    return "\n\n".join(parts)


def _fmt(value: Any, nd: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{nd}f}"
    return str(value)


def _run_context(run: dict[str, Any] | None) -> str:
    if not run:
        return "（学生还没有选择实验。可以回答算法原理与概念问题。）"
    alg = run.get("algorithm") or {}
    ds = run.get("dataset") or {}
    cfg = run.get("config") or {}
    m = (run.get("metrics") or {}).get("details") or {}
    exp = run.get("explanation") or {}
    lines = [
        f"实验：{alg.get('name')}（{alg.get('task')}） on {ds.get('name')}",
        f"数据：训练 {cfg.get('n_train')} 条 / 测试 {cfg.get('n_test')} 条；特征 {len(cfg.get('features') or [])} 个",
        f"参数：{json.dumps(cfg.get('params') or {}, ensure_ascii=False)}",
    ]
    if alg.get("task") == "classification":
        lines.append(
            "指标：准确率 {a}，宏 F1 {f}，平衡准确率 {b}，AUC {r}，训练集 {t}，基线 {base}".format(
                a=_fmt(m.get("accuracy")), f=_fmt(m.get("f1_macro")),
                b=_fmt(m.get("balanced_accuracy")), r=_fmt(m.get("roc_auc")),
                t=_fmt(m.get("train_score")), base=_fmt(m.get("baseline_accuracy")),
            )
        )
    elif alg.get("task") == "regression":
        lines.append(
            f"指标：R² {_fmt(m.get('r2'))}，MAE {_fmt(m.get('mae'))}，RMSE {_fmt(m.get('rmse'))}，"
            f"训练集 R² {_fmt(m.get('train_score'))}"
        )
    elif alg.get("task") == "clustering":
        lines.append(
            f"指标：轮廓系数 {_fmt(m.get('silhouette'))}，簇数 {m.get('n_clusters')}，"
            f"噪声比例 {_fmt(m.get('noise_ratio'))}"
        )
    else:
        lines.append(f"指标：累计解释方差 {_fmt(m.get('total_explained'))}，输出维度 {m.get('n_components')}")

    diags = exp.get("diagnostics") or []
    if diags:
        lines.append("诊断：" + "；".join(f"{d['title']}（{d['detail']}）" for d in diags[:3]))

    imp = run.get("importance") or []
    if imp:
        top = sorted(imp, key=lambda x: abs(x["value"]), reverse=True)[:4]
        lines.append("重要特征：" + "、".join(f"{x['name']}={x['value']:+.3f}" for x in top))

    model = run.get("model") or {}
    if model:
        bits = [f"估计器 {model.get('estimator')}"]
        for key, label in (("depth", "树深"), ("leaves", "叶子"), ("n_support", "支持向量")):
            if model.get(key) is not None:
                bits.append(f"{label} {model[key]}")
        lines.append("模型：" + "，".join(bits))

    try:
        from .registry import get_algorithm

        spec = get_algorithm(alg.get("id", ""))
        params = []
        for p in spec.params:
            scope = f"{p.min}–{p.max}" if p.min is not None and p.max is not None else ""
            params.append(f"{p.key}（当前 {cfg.get('params', {}).get(p.key)}，{p.label}{('，' + scope) if scope else ''}）")
        if params:
            lines.append("可调参数：" + "；".join(params))
    except Exception:  # noqa: BLE001
        pass
    return "\n".join(lines)


def _aco_context(ctx: dict[str, Any] | None) -> str:
    if not ctx:
        return ""
    def num(key, default=None):
        value = ctx.get(key, default)
        return value
    layout = {"random": "随机散点", "circle": "环形", "clusters": "三簇",
              "berlin52": "TSPLIB 坐标", "custom": "自定义坐标"}.get(
        str(num("layout", "")), str(num("layout", "")))
    lines = [
        "蚁群优化实验（TSP 路径规划）：",
        f"- 数据：{num('dataset_name') or '模拟城市'}；{num('n_cities')} 座城市，{layout}布局；"
        f"蚂蚁 {num('ants')} 只，迭代 {num('iterations')} 代",
        f"- 参数：alpha={num('alpha')}，beta={num('beta')}，rho={num('rho')}，seed={num('seed')}",
        f"- 结果：最优路径长度 {num('best_length')}，最近邻基线 {num('baseline_length')}，"
        f"相对基线改进 {num('improvement')}%",
        f"- 耗时：{num('runtime_ms')} ms",
    ]
    if num("optimal_length") is not None:
        lines.append(f"- 已知最优 {num('optimal_length')}，与最优差距 {num('optimal_gap')}%")
    if num("frame") is not None:
        lines.append(f"- 学生当前查看第 {num('frame')} 代，该代最优长度 {num('current_best')}")
    tour = ctx.get("tour") or []
    if tour:
        seq = " → ".join(str(int(i) + 1) for i in tour[:40])
        lines.append(f"- 最优访问顺序：{seq}" + (" → …" if len(tour) > 40 else ""))
    lines.append("这是搜索算法的结果，不是分类/回归指标；不要用准确率、R² 评价。")
    return "\n".join(lines)


def _build_messages(message: str, history: list[dict[str, str]],
                    run: dict[str, Any] | None, mode: str, level: str,
                    compare_with: str | None,
                    aco_context: dict[str, Any] | None = None) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    cards = _retrieve(message, run, 3, "aco" if aco_context else None)
    if compare_with:
        target = _resolve_card(compare_with)
        if target and target not in cards:
            cards.append(target)
    parts = []
    if run:
        parts.append(_run_context(run))
    if aco_context:
        parts.append(_aco_context(aco_context))
    context = "\n\n".join(parts) or "（学生还没有选择实验或优化任务。可以回答原理与概念问题。）"
    cards_text = _card_context(cards)
    compare_line = ""
    if mode == "compare" and compare_with:
        target = _resolve_card(compare_with)
        compare_line = f"\n\n【对比目标】{target['name'] if target else compare_with}"

    system = (
        SYSTEM_PROMPT
        + "\n\n" + LEVEL_PROMPTS.get(level, LEVEL_PROMPTS["beginner"])
        + ("\n\n" + MODE_PROMPTS[mode] if MODE_PROMPTS.get(mode) else "")
        + ("\n\n" + ACTION_PROMPT if run else "")
        + compare_line
        + "\n\n【上下文】\n" + context
        + ("\n\n【知识卡片】\n" + cards_text if cards_text else "")
    )
    messages = [{"role": "system", "content": system}]
    for h in (history or [])[-6:]:
        if h.get("role") in ("user", "assistant") and h.get("content"):
            messages.append({"role": h["role"], "content": str(h["content"])[:800]})
    messages.append({"role": "user", "content": message})
    return messages, cards


# ---------------------------------------------------------------- 离线回答

def _offline_answer(message: str, run: dict[str, Any] | None,
                    aco_context: dict[str, Any] | None = None) -> tuple[str, list[dict]]:
    cards = _retrieve(message, run, 2, "aco" if aco_context else None)
    parts: list[str] = []
    sources = [{"id": c["id"], "name": c["name"], "task": c.get("task", "")} for c in cards]

    if cards:
        c = cards[0]
        parts.append(f"**{c['name']}**：{c.get('intuition', '')}")
        steps = c.get("steps") or []
        if steps:
            parts.append("**它是怎么做的**\n" + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(steps[:5])))
        if c.get("formula"):
            parts.append(f"核心式子：`{c['formula']}`")
        if c.get("pitfalls"):
            parts.append("**容易踩的坑**\n" + "\n".join(f"- {p}" for p in c["pitfalls"][:3]))
    if run:
        m = (run.get("metrics") or {}).get("details") or {}
        exp = run.get("explanation") or {}
        bits = []
        if m.get("accuracy") is not None:
            bits.append(f"测试集准确率 {m['accuracy'] * 100:.1f}%")
        if m.get("r2") is not None:
            bits.append(f"测试集 R² = {m['r2']:.3f}")
        if m.get("silhouette") is not None:
            bits.append(f"轮廓系数 {m['silhouette']:.3f}")
        if bits:
            parts.append("**结合你这次的结果**：" + "；".join(bits) + "。")
        diags = exp.get("diagnostics") or []
        if diags:
            parts.append(f"最需要关注的是「{diags[0]['title']}」：{diags[0]['detail']}")
    if aco_context:
        best = aco_context.get("best_length")
        base = aco_context.get("baseline_length")
        imp = aco_context.get("improvement")
        bits = []
        if best is not None:
            bits.append(f"ACO 最优路径长度 {best}")
        if base is not None:
            bits.append(f"最近邻基线 {base}")
        if imp is not None:
            bits.append(f"相对基线改进 {imp}%")
        if aco_context.get("optimal_length") is not None:
            bits.append(f"已知最优 {aco_context.get('optimal_length')}，差距 {aco_context.get('optimal_gap')}%")
        if bits:
            parts.append("**结合这次蚁群搜索**：" + "；".join(bits) + "。")
        if aco_context.get("frame") is not None:
            parts.append(f"你当前回放到第 {aco_context['frame']} 代，该代最优 {aco_context.get('current_best')}。")
        parts.append("注意：ACO 是随机搜索，收敛快不等于解更好；要看多次运行和与基线的对比。")
    if not parts:
        parts.append(
            "我可以讲解算法原理、参数与常见误区，也可以结合你的实验结果回答。"
            "先跑一次实验，或直接问“过拟合是什么”“准确率和 F1 有什么区别”。"
        )
    parts.append(
        "> 当前是**离线知识库模式**：回答由知识卡与规则生成，不会编造数字。"
        "在「智能助手 → 模型设置」里填入 API Key 后，会自动切换为在线模型。"
    )
    return "\n\n".join(parts), sources


# ---------------------------------------------------------------- 在线调用

def _headers(cfg: dict[str, Any]) -> dict[str, str]:
    return {"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"}


def _payload(cfg: dict[str, Any], messages: list[dict], stream: bool, max_tokens: int | None = None) -> dict:
    return {
        "model": cfg["model"],
        "messages": messages,
        "temperature": cfg.get("temperature", 0.3),
        "max_tokens": max_tokens or cfg.get("max_tokens", 700),
        "stream": stream,
    }


async def test_connection() -> dict[str, Any]:
    cfg = settings.load()
    if not settings.is_configured(cfg):
        return {"ok": False, "message": "还没有配置 API Key 或地址。", "latency_ms": None}
    url = settings.chat_endpoint(cfg["base_url"])
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(25, connect=10)) as client:
            resp = await client.post(
                url, headers=_headers(cfg),
                json=_payload(cfg, [{"role": "user", "content": "只回复四个字：连接成功"}], False, 32),
            )
            resp.raise_for_status()
            data = resp.json()
        text = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
        return {"ok": True, "message": (text or "连接成功").strip()[:60],
                "latency_ms": int((time.perf_counter() - t0) * 1000), "model": cfg["model"]}
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text[:300] if exc.response is not None else str(exc)
        return {"ok": False, "message": f"HTTP {exc.response.status_code}：{detail}", "latency_ms": None}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "message": f"{type(exc).__name__}：{exc}", "latency_ms": None}


async def _call_llm(cfg: dict[str, Any], messages: list[dict]) -> str:
    url = settings.chat_endpoint(cfg["base_url"])
    async with httpx.AsyncClient(timeout=httpx.Timeout(90, connect=10)) as client:
        resp = await client.post(url, headers=_headers(cfg), json=_payload(cfg, messages, False))
        resp.raise_for_status()
        data = resp.json()
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError) as exc:
        raise AgentError("模型返回格式不符合 OpenAI 兼容协议。") from exc


async def _stream_llm(cfg: dict[str, Any], messages: list[dict]) -> AsyncIterator[str]:
    url = settings.chat_endpoint(cfg["base_url"])
    async with httpx.AsyncClient(timeout=httpx.Timeout(120, connect=10)) as client:
        async with client.stream("POST", url, headers=_headers(cfg), json=_payload(cfg, messages, True)) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", "ignore")[:300]
                raise AgentError(f"HTTP {resp.status_code}：{body}")
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    obj = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                delta = ((obj.get("choices") or [{}])[0].get("delta") or {}).get("content")
                if delta:
                    yield delta


# ---------------------------------------------------------------- 对外接口

async def chat(message: str, run_id: str | None, history: list[dict[str, str]],
               mode: str = "chat", level: str = "beginner",
               compare_with: str | None = None,
               aco_context: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = settings.load()
    run = storage.load_run_result(run_id) if run_id else None
    cards = _retrieve(message, run, 3, "aco" if aco_context else None)
    sources = [{"id": c["id"], "name": c["name"], "task": c.get("task", "")} for c in cards]

    if not settings.is_configured(cfg):
        answer, sources = _offline_answer(message, run, aco_context)
        return {"mode": "offline", "answer": answer, "sources": sources, "notice": ""}
    try:
        messages, cards = _build_messages(message, history, run, mode, level, compare_with, aco_context)
        answer = await _call_llm(cfg, messages)
        if not answer:
            raise AgentError("模型返回了空内容。")
        return {
            "mode": "llm", "answer": answer,
            "sources": [{"id": c["id"], "name": c["name"], "task": c.get("task", "")} for c in cards],
            "notice": "",
        }
    except Exception as exc:  # noqa: BLE001
        answer, sources = _offline_answer(message, run, aco_context)
        return {"mode": "offline", "answer": answer, "sources": sources,
                "notice": f"在线模型调用失败（{type(exc).__name__}），已回退到离线知识库。"}


async def stream_chat(message: str, run_id: str | None, history: list[dict[str, str]],
                      mode: str = "chat", level: str = "beginner",
                      compare_with: str | None = None,
                      aco_context: dict[str, Any] | None = None) -> AsyncIterator[dict[str, Any]]:
    cfg = settings.load()
    run = storage.load_run_result(run_id) if run_id else None

    if not settings.is_configured(cfg):
        answer, sources = _offline_answer(message, run, aco_context)
        yield {"type": "meta", "mode": "offline", "sources": sources, "notice": ""}
        yield {"type": "delta", "text": answer}
        yield {"type": "done"}
        return

    try:
        messages, cards = _build_messages(message, history, run, mode, level, compare_with, aco_context)
        sources = [{"id": c["id"], "name": c["name"], "task": c.get("task", "")} for c in cards]
        yield {"type": "meta", "mode": "llm", "model": cfg["model"], "sources": sources, "notice": ""}
        async for piece in _stream_llm(cfg, messages):
            yield {"type": "delta", "text": piece}
    except Exception as exc:  # noqa: BLE001
        answer, sources = _offline_answer(message, run, aco_context)
        yield {"type": "error", "message": f"{type(exc).__name__}：{exc}"}
        yield {"type": "delta", "text": "\n\n" + answer}
        yield {"type": "sources", "sources": sources}
    yield {"type": "done"}
