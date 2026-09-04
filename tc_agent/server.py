"""FastAPI service exposing the TC-Agent workflow."""

from __future__ import annotations

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .graph import run_workflow

app = FastAPI(title="TC LLM Agent", version="0.1.0")


class PredictRequest(BaseModel):
    time: str = Field(..., examples=["20190101_0000"])
    basins: list[str] | None = None
    mode: Literal["openai", "local_vl"] | None = None


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    return run_workflow(req.time, basins=req.basins, mode=req.mode)
