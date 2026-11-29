"""测验：优先让大模型生成单选题，失败或离线时退回知识卡自测题（开放题）。"""
from __future__ import annotations

import json
import re
from typing import Any

import httpx

from . import settings
from .knowledge import KNOWLEDGE


def _fallback(algorithm_id: str, n: int) -> dict[str, Any]:
    card = KNOWLEDGE[algorithm_id]
    questions = []
    for q in (card.get("quiz") or [])[:n]:
        questions.append({
            "stem": q["q"],
            "options": [],
            "answer": None,
            "explanation": q["a"],
            "open": True,
        })
    return {
        "mode": "offline",
        "algorithm": {"id": card["id"], "name": card["name"]},
        "questions": questions,
        "notice": "当前是离线模式：使用知识卡里的开放题，作答后请自行对照答案。",
    }


def _parse_json(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


async def generate(algorithm_id: str, n: int = 3) -> dict[str, Any]:
    card = KNOWLEDGE.get(algorithm_id)
    if not card:
        raise KeyError(algorithm_id)

    cfg = settings.load()
    if not settings.is_configured(cfg):
        return _fallback(algorithm_id, n)

    prompt = (
        f"基于下面的知识卡，为「{card['name']}」出 {n} 道由浅入深的单选题，面向本科生。\n"
        "要求：\n"
        "1. 覆盖原理、参数、结果诊断三个层面；\n"
        "2. 每题 4 个选项，只有 1 个正确答案；\n"
        "3. 干扰项要合理，能暴露常见误区；\n"
        "4. 解析用 1–2 句话说明为什么对、为什么错；\n"
        "5. 只输出 JSON，不要 Markdown 代码块。\n\n"
        f"知识卡：\n直觉：{card.get('intuition','')}\n"
        f"步骤：{'；'.join(card.get('steps') or [])}\n"
        f"公式：{card.get('formula','')}\n"
        f"误区：{'；'.join(card.get('pitfalls') or [])}\n"
        f"参数：{'；'.join(p['name'] + '=' + p['meaning'] for p in (card.get('params') or []))}\n\n"
        '输出格式：{"questions":[{"stem":"题干","options":["A","B","C","D"],'
        '"answer":0,"explanation":"解析"}]}'
    )
    url = settings.chat_endpoint(cfg["base_url"])
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(60, connect=10)) as client:
            resp = await client.post(
                url,
                headers={"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"},
                json={
                    "model": cfg["model"],
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.4,
                    "max_tokens": 1200,
                },
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"]
    except Exception:  # noqa: BLE001
        out = _fallback(algorithm_id, n)
        out["notice"] = "在线模型生成失败，已退回知识卡开放题。"
        return out

    data = _parse_json(text)
    raw = (data or {}).get("questions") or []
    questions = []
    for q in raw:
        options = q.get("options") or []
        answer = q.get("answer")
        if not q.get("stem") or len(options) < 2 or not isinstance(answer, int) or not (0 <= answer < len(options)):
            continue
        questions.append({
            "stem": str(q["stem"]),
            "options": [str(o) for o in options],
            "answer": answer,
            "explanation": str(q.get("explanation", "")),
            "open": False,
        })
    if len(questions) < 1:
        out = _fallback(algorithm_id, n)
        out["notice"] = "模型返回格式无法解析，已退回知识卡开放题。"
        return out
    return {
        "mode": "llm",
        "algorithm": {"id": card["id"], "name": card["name"]},
        "questions": questions[:n],
        "notice": "",
    }
