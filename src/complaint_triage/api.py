"""FastAPI service for the AraBERT models.

Run: uv run --group serve uvicorn complaint_triage.api:create_default_app --factory
"""

from typing import Annotated, Protocol

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from complaint_triage.routing import MAX_TEXT_CHARS, triage


class Predictor(Protocol):
    device: str
    model_names: dict[str, str]
    thresholds: dict[str, float]

    def predict_proba(self, text: str) -> dict[str, dict[str, float]]: ...


class PredictRequest(BaseModel):
    text: Annotated[str, Field(max_length=MAX_TEXT_CHARS)]

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be empty")
        return v


class TargetPrediction(BaseModel):
    label: str
    confidence: float
    needs_review: bool


class PredictResponse(BaseModel):
    category: TargetPrediction
    urgency: TargetPrediction
    needs_review: bool
    safety_signals: list[str]
    review_reasons: list[str]


def create_app(predictor: Predictor) -> FastAPI:
    app = FastAPI(
        title="labor-complaint-triage",
        description="Research prototype on synthetic data. Not an official HRSD system.",
    )

    # The default handler echoes the submitted text in "input" (and ctx can carry it too).
    # Keep only fields that never contain the complaint.
    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        detail = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "device": predictor.device,
            "models": predictor.model_names,
            "thresholds": predictor.thresholds,
        }

    @app.post("/predict")
    def predict(req: PredictRequest) -> PredictResponse:
        result = triage(req.text, predictor.predict_proba(req.text), predictor.thresholds)
        return PredictResponse(
            **{t: TargetPrediction(**vars(d)) for t, d in result.decisions.items()},
            needs_review=result.needs_review,
            safety_signals=result.safety_signals,
            review_reasons=result.review_reasons,
        )

    return app


def create_default_app() -> FastAPI:
    # Imported here so that the API module and its tests do not need torch.
    from complaint_triage.predictor import AraBERTPredictor

    return create_app(AraBERTPredictor())
