"""API 请求/响应模型。"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Task = Literal["classification", "regression", "clustering", "reduction"]


class SampleRequest(BaseModel):
    key: str


class SyntheticRequest(BaseModel):
    preset: str = "blobs"
    n_samples: int = Field(default=300, ge=30, le=20_000)
    n_features: int = Field(default=2, ge=2, le=30)
    n_classes: int = Field(default=3, ge=2, le=10)
    noise: float = Field(default=0.5, ge=0.0, le=5.0)
    seed: int = 42


class UploadRequest(BaseModel):
    filename: str = "data.csv"
    content_base64: str


class TextRequest(BaseModel):
    name: str = "粘贴数据"
    text: str


class TableRequest(BaseModel):
    name: str = "手工数据"
    columns: list[str]
    rows: list[list[Any]]


class PreprocessConfig(BaseModel):
    missing: Literal["median", "drop"] = "median"
    scaling: Literal["standard", "minmax", "none"] = "standard"
    test_size: float = Field(default=0.25, gt=0.05, lt=0.6)
    cv: int = Field(default=5, ge=2, le=10)
    seed: int = 42


class PredictionIn(BaseModel):
    bucket: str | None = None
    overfit: str | None = None
    confidence: int = Field(default=3, ge=1, le=5)
    note: str = ""


class ExperimentRequest(BaseModel):
    dataset_id: str
    algorithm_id: str
    target: str | None = None
    features: list[str] | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    preprocessing: PreprocessConfig = Field(default_factory=PreprocessConfig)
    prediction: PredictionIn | None = None


class WorksheetIn(BaseModel):
    text: str = ""


class RerunIn(BaseModel):
    overrides: dict[str, Any] = Field(default_factory=dict)
    prediction: PredictionIn | None = None


class CompareIn(BaseModel):
    ids: list[str] = Field(min_length=2, max_length=2)


class PredictIn(BaseModel):
    rows: list[dict[str, Any]] = Field(default_factory=list)
    csv_text: str | None = None


class QuizIn(BaseModel):
    algorithm_id: str
    n: int = Field(default=3, ge=1, le=5)


class AgentChatRequest(BaseModel):
    message: str
    run_id: str | None = None
    history: list[dict[str, str]] = Field(default_factory=list)
    mode: Literal["chat", "lesson", "quiz", "compare", "socratic"] = "chat"
    level: Literal["beginner", "advanced"] = "beginner"
    compare_with: str | None = None


class LLMSettingsIn(BaseModel):
    enabled: bool | None = None
    base_url: str | None = None
    model: str | None = None
    api_key: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    clear_key: bool = False
