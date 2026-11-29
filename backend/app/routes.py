"""HTTP 路由。"""
from __future__ import annotations

import json
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse

from . import (
    aco,
    agent,
    codegen,
    compare,
    data,
    predict,
    quiz,
    report,
    runner,
    settings as llm_settings,
    shares,
    storage,
)
from .config import ROOT, app_mode
from .knowledge import get_knowledge, list_knowledge
from .registry import get_algorithm, list_algorithms, to_dict
from .schemas import (
    ACORequest,
    AgentChatRequest,
    CompareIn,
    ExperimentRequest,
    LLMSettingsIn,
    PredictIn,
    PreprocessConfig,
    QuizIn,
    RerunIn,
    SampleRequest,
    SyntheticRequest,
    TableRequest,
    TextRequest,
    UploadRequest,
    WorksheetIn,
)

router = APIRouter(prefix="/api")


@router.get("/health")
def health() -> dict:
    return {"ok": True, "service": "ml-studio"}


@router.get("/app-config")
def app_config() -> dict:
    mode = app_mode()
    return {"mode": mode, "label": {"both": "通用版", "teacher": "教师版", "student": "学生版"}[mode]}


@router.get("/manual", include_in_schema=False)
def manual() -> Response:
    path = ROOT / "docs" / "MLStudio-使用说明书.html"
    if not path.exists():
        raise HTTPException(404, "使用说明书还没有生成。")
    return FileResponse(path, media_type="text/html; charset=utf-8")


# ---------------------------------------------------------------- 算法与知识

@router.get("/algorithms")
def algorithms() -> dict:
    return {"items": list_algorithms()}


@router.get("/algorithms/{algorithm_id}")
def algorithm_detail(algorithm_id: str) -> dict:
    try:
        spec = get_algorithm(algorithm_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    payload = to_dict(spec)
    payload["knowledge"] = get_knowledge(spec.knowledge_id)
    return payload


@router.get("/knowledge")
def knowledge_list() -> dict:
    return {"items": list_knowledge()}


@router.get("/knowledge/{kid}")
def knowledge_detail(kid: str) -> dict:
    card = get_knowledge(kid)
    if not card:
        raise HTTPException(404, f"没有找到知识卡：{kid}")
    return card


# ---------------------------------------------------------------- 数据

def _dataset_payload(meta: dict[str, Any]) -> dict[str, Any]:
    df = data.load_dataset_frame(meta["id"])
    target = data.suggest_target(df)
    task = None
    if target:
        try:
            task = data.infer_task(df, target)
        except Exception:  # noqa: BLE001
            task = None
    return {
        "id": meta["id"],
        "name": meta["name"],
        "source": meta.get("source", ""),
        "created_at": meta.get("created_at"),
        "profile": meta.get("profile") or data.profile(df),
        "suggested_target": target,
        "suggested_task": task,
    }


def _create(df: pd.DataFrame, name: str, source: str) -> dict[str, Any]:
    try:
        meta = data.save_dataset(df, data.safe_name(name), source)
        storage.save_dataset_meta(meta)
        return _dataset_payload(meta)
    except data.DataError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/samples")
def samples() -> dict:
    return {"items": data.SAMPLES}


@router.get("/synthetic-presets")
def synthetic_presets() -> dict:
    return {"items": data.SYNTHETIC_PRESETS}


@router.get("/datasets")
def datasets(limit: int = 50) -> dict:
    return {"items": storage.list_datasets(limit)}


@router.post("/datasets/sample")
def dataset_sample(req: SampleRequest) -> dict:
    try:
        df = data.load_sample(req.key)
    except data.DataError as exc:
        raise HTTPException(400, str(exc)) from exc
    label = next((s["name"] for s in data.SAMPLES if s["key"] == req.key), req.key)
    return _create(df, label, f"sample:{req.key}")


@router.post("/datasets/synthetic")
def dataset_synthetic(req: SyntheticRequest) -> dict:
    try:
        df, target = data.make_synthetic(
            req.preset, req.n_samples, req.n_features, req.n_classes, req.noise, req.seed
        )
    except data.DataError as exc:
        raise HTTPException(400, str(exc)) from exc
    meta = data.synthetic_preset_meta(req.preset)
    return _create(df, f"{meta['name']} · {req.n_samples} 条", f"synthetic:{req.preset}")


@router.post("/datasets/upload")
def dataset_upload(req: UploadRequest) -> dict:
    try:
        raw = data.decode_upload(req.content_base64)
        df = data.parse_bytes(req.filename, raw)
    except data.DataError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _create(df, req.filename.rsplit(".", 1)[0] or "上传数据", "upload")


@router.post("/datasets/text")
def dataset_text(req: TextRequest) -> dict:
    try:
        df = data.parse_csv_text(req.text)
    except data.DataError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _create(df, req.name or "粘贴数据", "paste")


@router.post("/datasets/table")
def dataset_table(req: TableRequest) -> dict:
    try:
        df = data.parse_table(req.columns, req.rows)
    except data.DataError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _create(df, req.name or "手工数据", "table")


@router.get("/datasets/{dataset_id}")
def dataset_detail(dataset_id: str) -> dict:
    try:
        meta = data.load_dataset_meta(dataset_id)
    except data.DataError as exc:
        raise HTTPException(404, str(exc)) from exc
    return _dataset_payload(meta)


# ---------------------------------------------------------------- 实验

@router.post("/experiments")
def create_experiment(req: ExperimentRequest) -> dict:
    try:
        return runner.run_experiment(
            dataset_id=req.dataset_id,
            algorithm_id=req.algorithm_id,
            target=req.target,
            features=req.features,
            params_in=req.params,
            cfg=req.preprocessing,
            prediction=req.prediction.model_dump() if req.prediction else None,
        )
    except (runner.RunError, data.DataError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"训练失败：{type(exc).__name__}: {exc}") from exc


@router.get("/experiments")
def experiments(limit: int = 100) -> dict:
    return {"items": storage.list_runs(limit)}


@router.get("/experiments/{run_id}")
def experiment_detail(run_id: str) -> dict:
    result = storage.load_run_result(run_id)
    if not result:
        raise HTTPException(404, "实验记录不存在。")
    return result


@router.delete("/experiments/{run_id}")
def experiment_delete(run_id: str) -> dict:
    ok = storage.delete_run(run_id)
    if not ok:
        raise HTTPException(404, "实验记录不存在。")
    return {"ok": True}


@router.get("/experiments/{run_id}/report")
def experiment_report(run_id: str, format: str = "html") -> Response:
    result = storage.load_run_result(run_id)
    if not result:
        raise HTTPException(404, "实验记录不存在。")
    fmt = format.lower()
    if fmt == "docx":
        blob = report.build_docx(result)
        return Response(
            blob,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": f'attachment; filename="ml_report_{run_id}.docx"'},
        )
    html = report.build_html(result)
    return Response(
        html,
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f'inline; filename="ml_report_{run_id}.html"'},
    )


# ---------------------------------------------------------------- 扩展能力

@router.post("/experiments/compare")
def compare_experiments(req: CompareIn) -> dict:
    try:
        return compare.compare(req.ids)
    except compare.CompareError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/experiments/{run_id}/rerun")
def rerun_experiment(run_id: str, req: RerunIn) -> dict:
    result = storage.load_run_result(run_id)
    if not result:
        raise HTTPException(404, "实验记录不存在。")
    try:
        cfg = PreprocessConfig(**result["config"]["preprocessing"])
        spec = get_algorithm(result["algorithm"]["id"])
        allowed = {p.key for p in spec.params}
        unknown = [k for k in (req.overrides or {}) if k not in allowed]
        if unknown:
            raise HTTPException(400, f"这些参数不属于当前算法：{'、'.join(unknown)}")
        params = {**(result["config"].get("params") or {}), **(req.overrides or {})}
        return runner.run_experiment(
            dataset_id=result["dataset"]["id"],
            algorithm_id=result["algorithm"]["id"],
            target=result["config"].get("target"),
            features=result["config"].get("features"),
            params_in=params,
            cfg=cfg,
            prediction=req.prediction.model_dump() if req.prediction else None,
        )
    except (runner.RunError, data.DataError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"重跑失败：{type(exc).__name__}: {exc}") from exc


@router.patch("/experiments/{run_id}/worksheet")
def save_worksheet(run_id: str, req: WorksheetIn) -> dict:
    result = storage.load_run_result(run_id)
    if not result:
        raise HTTPException(404, "实验记录不存在。")
    result["worksheet"] = req.text[:5000]
    storage.save_result(result)
    return {"ok": True, "worksheet": result["worksheet"]}


@router.post("/experiments/{run_id}/share")
def share_experiment(run_id: str) -> dict:
    payload = shares.create_share(run_id)
    if not payload:
        raise HTTPException(404, "实验记录不存在。")
    return payload


@router.get("/public/shares/{token}")
def public_share(token: str) -> dict:
    result = shares.share_result(token)
    if not result:
        raise HTTPException(404, "分享链接不存在或已失效。")
    return result


@router.get("/public/shares/{token}/report")
def public_share_report(token: str, format: str = "html") -> Response:
    result = shares.share_result(token)
    if not result:
        raise HTTPException(404, "分享链接不存在或已失效。")
    if format.lower() == "docx":
        blob = report.build_docx(result)
        return Response(
            blob,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": f'attachment; filename="ml_share_{token}.docx"'},
        )
    return Response(report.build_html(result), media_type="text/html; charset=utf-8")


@router.get("/experiments/{run_id}/predict-schema")
def predict_schema(run_id: str) -> dict:
    result = storage.load_run_result(run_id)
    if not result:
        raise HTTPException(404, "实验记录不存在。")
    try:
        return predict.predict_schema(result)
    except data.DataError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/experiments/{run_id}/predict")
def predict_rows(run_id: str, req: PredictIn) -> dict:
    try:
        return predict.predict(run_id, req.rows, req.csv_text)
    except predict.PredictError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/experiments/{run_id}/code")
def experiment_code(run_id: str) -> dict:
    result = storage.load_run_result(run_id)
    if not result:
        raise HTTPException(404, "实验记录不存在。")
    return {"code": codegen.build_code(result), "language": "python"}


@router.post("/quiz")
async def create_quiz(req: QuizIn) -> dict:
    try:
        return await quiz.generate(req.algorithm_id, req.n)
    except KeyError as exc:
        raise HTTPException(404, "没有这个算法的知识卡。") from exc


@router.post("/aco/solve")
def aco_solve(req: ACORequest) -> dict:
    try:
        return aco.solve(**req.model_dump())
    except aco.ACOError as exc:
        raise HTTPException(400, str(exc)) from exc


# ---------------------------------------------------------------- 智能体（在线 / 离线）

@router.get("/settings/llm")
def get_llm_settings() -> dict:
    return llm_settings.public()


@router.put("/settings/llm")
def put_llm_settings(req: LLMSettingsIn) -> dict:
    try:
        return llm_settings.save(req.model_dump(exclude_none=True))
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, f"配置不合法：{exc}") from exc


@router.post("/settings/llm/test")
async def test_llm() -> dict:
    return await agent.test_connection()


@router.post("/agent/chat")
async def agent_chat(req: AgentChatRequest) -> dict:
    if not req.message.strip():
        raise HTTPException(400, "问题不能为空。")
    return await agent.chat(req.message, req.run_id, req.history,
                            req.mode, req.level, req.compare_with, req.aco_context)


@router.post("/agent/stream")
async def agent_stream(req: AgentChatRequest) -> StreamingResponse:
    if not req.message.strip():
        raise HTTPException(400, "问题不能为空。")

    async def gen():
        async for ev in agent.stream_chat(req.message, req.run_id, req.history,
                                          req.mode, req.level, req.compare_with, req.aco_context):
            yield "data: " + json.dumps(ev, ensure_ascii=False) + "\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
