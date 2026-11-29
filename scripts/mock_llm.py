"""本地模拟一个 OpenAI 兼容接口，用于验证在线模型链路（不需要真 Key）。

用法：python scripts/mock_llm.py   # 监听 8020
"""
from __future__ import annotations

import asyncio
import json

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI(title="mock-openai")


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    system = messages[0]["content"] if messages else ""
    last = messages[-1]["content"] if messages else ""
    if "单选题" in last:
        payload = {"questions": [
            {
                "stem": "KNN 中 k=1 时训练集准确率为什么通常是 100%？",
                "options": ["因为模型没有训练", "每个训练样本的最近邻是它自己", "因为数据没有噪声", "因为 k 太小无法预测"],
                "answer": 1,
                "explanation": "1-NN 预测时找最近邻，训练样本自己就是最近的，所以必然判对。",
            },
            {
                "stem": "k 增大时，KNN 的偏差和方差通常怎么变？",
                "options": ["偏差增大、方差减小", "偏差减小、方差增大", "两者都增大", "两者都不变"],
                "answer": 0,
                "explanation": "邻居越多，边界越平滑，偏差上升、方差下降。",
            },
            {
                "stem": "KNN 之前必须标准化的主要原因是？",
                "options": ["让训练更快", "避免量纲大的特征主导距离", "提高模型容量", "防止过拟合"],
                "answer": 1,
                "explanation": "KNN 依赖距离，量纲差异会让距离被大数值特征垄断。",
            },
        ]}
        return {"choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}]}
    has_context = "实验上下文" in system
    has_cards = "知识卡片" in system
    mode = "普通"
    if "【教学模式：系统讲解】" in system:
        mode = "讲解"
    elif "【教学模式：出题自测】" in system:
        mode = "出题"
    elif "【教学模式：算法对比】" in system:
        mode = "对比"
    reply = (
        f"模拟回复：收到「{last[:40]}」。模式={mode}，"
        f"上下文={'有' if has_context else '无'}，知识卡={'有' if has_cards else '无'}。"
    )
    if "操作协议" in system and ("重跑" in last or "改成" in last or "改到" in last):
        reply += '\n{"action":"rerun","params":{"n_neighbors":15},"reason":"按你的要求调整邻居数"}'
    if body.get("stream"):
        async def gen():
            for i in range(0, len(reply), 10):
                chunk = {"choices": [{"delta": {"content": reply[i:i + 10]}}]}
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.01)
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    return {"choices": [{"message": {"content": reply}}], "usage": {"total_tokens": 42}}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8020, log_level="warning")
