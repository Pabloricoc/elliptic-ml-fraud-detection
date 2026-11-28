"""Serve S1 confirmation-time scores and S2 end-of-step triage from frozen models."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .inference import (
    FrozenModel,
    FrozenSeedAverage,
    load_frozen_model,
    load_seed_average,
    predict_scores,
)
from .model_features import ancestry_features
from .observability import (
    ServiceMetrics,
    install_observability,
    log_event,
    service_logger,
)
from .runs import read_json
from .schema import FEATURE_COLUMNS, DatasetError
from .triage import top_contributions, triage_step

TransactionId = Annotated[
    str, StringConstraints(strict=True, max_length=128, pattern=r"^[0-9]+$")
]
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
MAX_TRIAGE_TRANSACTIONS = 10_000
MAX_TRIAGE_EDGES = 30_000


class FundingEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: TransactionId
    target_id: TransactionId


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: TransactionId
    transactions: list[TransactionId] = Field(min_length=1, max_length=10_000)
    funding_edges: list[FundingEdge] = Field(max_length=25_000)

    @model_validator(mode="after")
    def validate_transactions(self) -> "ScoreRequest":
        ids = set(self.transactions)
        if len(ids) != len(self.transactions):
            raise ValueError("Transaction IDs must be unique.")
        if self.transaction_id not in ids:
            raise ValueError("The scored transaction must appear in transactions.")
        return self


class TriageTransaction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: TransactionId
    features: list[FiniteFloat] = Field(
        min_length=len(FEATURE_COLUMNS),
        max_length=len(FEATURE_COLUMNS),
        description="The 165 anonymous release values in file order "
        "(feature_001 to feature_165), excluding the time step.",
    )


class TriageRequest(BaseModel):
    """One completed time step: all its transactions and funding edges."""

    model_config = ConfigDict(extra="forbid")

    transactions: list[TriageTransaction] = Field(
        min_length=1, max_length=MAX_TRIAGE_TRANSACTIONS
    )
    funding_edges: list[FundingEdge] = Field(max_length=MAX_TRIAGE_EDGES)
    review_budget: int | None = Field(
        default=None,
        ge=1,
        le=500,
        description="Queue capacity for this step. Defaults to the frozen budget.",
    )
    explain: bool = True

    @model_validator(mode="after")
    def validate_batch(self) -> "TriageRequest":
        ids = {item.transaction_id for item in self.transactions}
        if len(ids) != len(self.transactions):
            raise ValueError("Transaction IDs must be unique.")
        for edge in self.funding_edges:
            if edge.source_id not in ids or edge.target_id not in ids:
                raise ValueError(
                    "Every funding edge must connect two supplied transactions."
                )
        return self


class Contribution(BaseModel):
    feature: str
    shap_log_odds: float


class QueuedTransaction(BaseModel):
    transaction_id: str
    review_rank: int
    risk_score: float
    above_threshold: bool
    base_log_odds: float | None = None
    top_contributions: list[Contribution] = []


class TriageResponse(BaseModel):
    scenario: Literal["S2 end-of-step batch triage"] = "S2 end-of-step batch triage"
    availability_assumption: Literal["conditional on A1"] = "conditional on A1"
    model_sha256: str
    threshold: float
    review_budget: int
    scored: int
    above_threshold: int
    explanation_units: Literal["mean member log-odds"] | None = None
    max_explanation_residual: float | None = None
    queue: list[QueuedTransaction]


class ReadyResponse(BaseModel):
    status: Literal["ready"] = "ready"
    s1_score: bool
    s2_triage: bool


class HealthResponse(BaseModel):
    status: Literal["ready"] = "ready"
    model: str
    model_sha256: str
    triage_model_sha256: str | None = None


class ScoreResponse(BaseModel):
    transaction_id: str
    risk_score: float
    threshold: float
    above_threshold: bool
    model_sha256: str


def _load_triage(directory: Path | None) -> tuple[FrozenSeedAverage, int] | None:
    if directory is None:
        configured = os.environ.get("ELLIPTIC_TRIAGE_RUN")
        if not configured:
            return None
        directory = Path(configured)
    manifest = read_json(directory / "manifest.json")
    budget = manifest.get("review_budget_per_step")
    if type(budget) is not int or budget < 1:
        raise DatasetError("The triage manifest needs a positive review budget.")
    return load_seed_average(directory, manifest), budget


def create_app(
    model_run: Path | None = None, triage_run: Path | None = None
) -> FastAPI:
    """Load the S1 model and, when configured, the S2 triage ensemble at startup."""
    metrics = ServiceMetrics()
    logger = service_logger()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        directory = model_run
        if directory is None:
            configured = os.environ.get("ELLIPTIC_MODEL_RUN")
            if not configured:
                raise RuntimeError(
                    "Set ELLIPTIC_MODEL_RUN to a trusted training directory."
                )
            directory = Path(configured)
        manifest = read_json(directory / "manifest.json")
        if manifest.get("schema_version", 1) != 1:
            raise DatasetError("The S1 endpoint serves only legacy model manifests.")
        app.state.model = load_frozen_model(directory, manifest)
        app.state.triage = _load_triage(triage_run)
        metrics.models.labels("S1", app.state.model.sha256).set(1)
        if app.state.triage is not None:
            metrics.models.labels("S2", app.state.triage[0].sha256).set(1)
        log_event(
            logger,
            "startup",
            s1_model_sha256=app.state.model.sha256,
            s2_model_sha256=None
            if app.state.triage is None
            else app.state.triage[0].sha256,
        )
        yield

    app = FastAPI(title="Elliptic Fraud Scoring", version="2.0.0", lifespan=lifespan)
    app.state.metrics = metrics
    install_observability(app, metrics, logger)

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        return metrics.exposition()

    @app.get("/ready")
    def ready(request: Request) -> ReadyResponse:
        """Report which frozen models are loaded and able to serve."""
        return ReadyResponse(
            s1_score=getattr(request.app.state, "model", None) is not None,
            s2_triage=getattr(request.app.state, "triage", None) is not None,
        )

    @app.get("/health", response_model_exclude_none=True)
    def health(request: Request) -> HealthResponse:
        model: FrozenModel = request.app.state.model
        triage = request.app.state.triage
        return HealthResponse(
            model=model.name,
            model_sha256=model.sha256,
            triage_model_sha256=None if triage is None else triage[0].sha256,
        )

    @app.post(
        "/v1/score",
        responses={422: {"description": "Invalid transaction or funding graph"}},
    )
    def score(payload: ScoreRequest, request: Request) -> ScoreResponse:
        model: FrozenModel = request.app.state.model
        edges = pd.DataFrame(
            [(edge.source_id, edge.target_id) for edge in payload.funding_edges],
            columns=["source_id", "target_id"],
        )
        try:
            features = ancestry_features(
                pd.Index(payload.transactions, name="tx_id"), edges
            )
        except DatasetError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        risk = float(
            predict_scores(model.pipeline, features.loc[[payload.transaction_id]]).iloc[
                0
            ]
        )
        metrics.observe_scores("v1_score", [risk])
        return ScoreResponse(
            transaction_id=payload.transaction_id,
            risk_score=risk,
            threshold=model.threshold,
            above_threshold=risk >= model.threshold,
            model_sha256=model.sha256,
        )

    @app.post(
        "/v2/triage",
        responses={
            422: {"description": "Invalid step batch or funding graph"},
            503: {"description": "No S2 triage model is configured"},
        },
    )
    def triage(payload: TriageRequest, request: Request) -> TriageResponse:
        """Rank one completed step for review with the S2 ensemble (conditional on A1)."""
        loaded = request.app.state.triage
        if loaded is None:
            raise HTTPException(
                status_code=503, detail="Set ELLIPTIC_TRIAGE_RUN to enable S2 triage."
            )
        ensemble, default_budget = loaded
        budget = payload.review_budget or default_budget
        ids = [item.transaction_id for item in payload.transactions]
        values = np.array(
            [item.features for item in payload.transactions], dtype="float64"
        )
        edges = pd.DataFrame(
            [(edge.source_id, edge.target_id) for edge in payload.funding_edges],
            columns=["source_id", "target_id"],
        )
        try:
            result = triage_step(
                ensemble, ids, values, edges, budget=budget, explain=payload.explain
            )
        except DatasetError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        metrics.observe_scores("v2_triage", result.ranked["risk_score"])
        queue = []
        for tx_id, row in result.queue.iterrows():
            explained = result.contributions is not None
            queue.append(
                QueuedTransaction(
                    transaction_id=str(tx_id),
                    review_rank=int(row["review_rank"]),
                    risk_score=float(row["risk_score"]),
                    above_threshold=bool(row["above_threshold"]),
                    base_log_odds=float(result.base[tx_id]) if explained else None,
                    top_contributions=[
                        Contribution(feature=name, shap_log_odds=value)
                        for name, value in top_contributions(
                            result.contributions.loc[tx_id]
                        )
                    ]
                    if explained
                    else [],
                )
            )
        return TriageResponse(
            model_sha256=ensemble.sha256,
            threshold=ensemble.threshold,
            review_budget=budget,
            scored=len(result.ranked),
            above_threshold=int(result.ranked["above_threshold"].sum()),
            explanation_units="mean member log-odds" if payload.explain else None,
            max_explanation_residual=result.residual,
            queue=queue,
        )

    return app
