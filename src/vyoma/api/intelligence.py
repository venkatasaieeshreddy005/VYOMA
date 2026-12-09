"""Phase 5, 6, 7 FastAPI Router: 7 Real Models + SHAP + Unified Risk Engine + Digital Twin."""
from __future__ import annotations

import os
import pathlib
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from vyoma.registry.catalog import build_registry_manifest
from vyoma.risk_engine import VyomaRiskEngine
from vyoma.simulation.twin import LogisticsDigitalTwin

router = APIRouter(prefix="/api", tags=["VYOMA Intelligence & Digital Twin"])

_RISK_ENGINE: VyomaRiskEngine | None = None
_TWIN: LogisticsDigitalTwin | None = None


def _resolve_jobs_dir() -> pathlib.Path:
    env_dir = os.environ.get("VYOMA_JOBS_DIR")
    if env_dir and pathlib.Path(env_dir).exists():
        return pathlib.Path(env_dir)
    for candidate in (
        pathlib.Path("/content/drive/MyDrive/vyoma/jobs"),
        pathlib.Path("models/jobs"),
        pathlib.Path("jobs"),
        pathlib.Path("submission_pack/models"),
    ):
        if candidate.exists():
            return candidate
    return pathlib.Path("jobs")


def get_risk_engine() -> VyomaRiskEngine:
    global _RISK_ENGINE
    if _RISK_ENGINE is None:
        _RISK_ENGINE = VyomaRiskEngine(_resolve_jobs_dir())
    return _RISK_ENGINE


def get_twin() -> LogisticsDigitalTwin:
    global _TWIN
    if _TWIN is None:
        _TWIN = LogisticsDigitalTwin(get_risk_engine())
    return _TWIN


class FeatureRequest(BaseModel):
    features: dict[str, float] = Field(default_factory=dict, description="Input feature dictionary; omitted features use training medians.")
    explain: bool = Field(default=True, description="Include SHAP top reasons.")
    top_k: int = Field(default=3, ge=1, le=10)


class UnifiedRiskRequest(BaseModel):
    order_features: dict[str, float] = Field(default_factory=lambda: {"distance_km": 6.5, "accept_min_of_day": 660, "courier_wave_size": 32, "aoi_wave_density": 18})
    stop_features: dict[str, float] = Field(default_factory=lambda: {"pkg_count": 2, "has_time_window": 1, "min_tw_hours": 2.0, "hist_grid_fail_rate": 0.04})
    route_features: dict[str, float] = Field(default_factory=lambda: {"zone_revisit_rate": 0.12, "detour_spread_ratio": 4.2, "max_hop_km": 6.0, "capacity_util": 0.82})
    zone_demand_features: dict[str, float] = Field(default_factory=lambda: {"lag_1d_orders": 85, "lag_7d_orders": 80, "rolling_7d_mean": 82, "ewm_7d_mean": 84, "month": 8})
    zone_returns_features: dict[str, float] = Field(default_factory=lambda: {"lag_1d_pickups": 28, "lag_7d_pickups": 25, "rolling_7d_mean": 26, "ewm_7d_mean": 27, "month": 8})
    sla_budget_min: float = 240.0
    available_slot_capacity: float = 120.0


class DigitalTwinRequest(BaseModel):
    orders: int = Field(default=5000, ge=1, le=500000)
    agents: int = Field(default=400, ge=1, le=50000)
    traffic: str = Field(default="high", description="low | normal | high | severe")
    weather: str = Field(default="rain", description="clear | rain | storm | heatwave")
    avg_distance_km: float = Field(default=4.2, ge=0.5, le=50.0)
    shift_minutes: float = Field(default=480.0, ge=60.0, le=720.0)
    sla_budget_min: float = Field(default=240.0, ge=30.0, le=720.0)


@router.get("/registry/models", summary="Phase 5: List all 7 active real-world champions and metrics")
def list_registry_models() -> dict[str, Any]:
    return build_registry_manifest(_resolve_jobs_dir())


def _run_model(name: str, req: FeatureRequest) -> dict[str, Any]:
    eng = get_risk_engine()
    if name not in eng.bundles:
        raise HTTPException(status_code=404, detail=f"Model {name!r} not found in {_resolve_jobs_dir()}")
    return eng.predict_model(name, req.features, explain=req.explain, top_k=req.top_k)


@router.post("/predict/demand", summary="AI-01: Zone-slot order demand forecast + SHAP")
def predict_demand(req: FeatureRequest) -> dict[str, Any]:
    return _run_model("demand", req)


@router.post("/predict/service_time", summary="AI-02: Stop service time prediction + SHAP")
def predict_service_time(req: FeatureRequest) -> dict[str, Any]:
    return _run_model("service_time", req)


@router.post("/predict/travel_time", summary="AI-03: Dispatch-to-delivery travel time + SHAP")
def predict_travel_time(req: FeatureRequest) -> dict[str, Any]:
    return _run_model("travel_time", req)


@router.post("/predict/returns", summary="AI-04: Zone-slot pickup/return volume + SHAP")
def predict_returns(req: FeatureRequest) -> dict[str, Any]:
    return _run_model("returns", req)


@router.post("/predict/sla_risk", summary="AI-05: Calibrated SLA breach probability + SHAP")
def predict_sla_risk(req: FeatureRequest) -> dict[str, Any]:
    return _run_model("sla_risk", req)


@router.post("/predict/failure", summary="AI-05: Calibrated delivery failure probability + SHAP")
def predict_failure(req: FeatureRequest) -> dict[str, Any]:
    return _run_model("delivery_failure", req)


@router.post("/predict/anomaly", summary="AI-07: Route execution anomaly score + SHAP")
def predict_anomaly(req: FeatureRequest) -> dict[str, Any]:
    return _run_model("anomaly", req)


@router.post("/predict/risk", summary="Phase 2: Unified 0-100 Operational Risk Score across all 7 models")
def predict_unified_risk(req: UnifiedRiskRequest) -> dict[str, Any]:
    return get_risk_engine().assess_operational_risk(**req.model_dump())


@router.post("/simulate/twin", summary="Phase 7: Logistics Digital Twin Monte Carlo Simulator")
def simulate_digital_twin(req: DigitalTwinRequest) -> dict[str, Any]:
    return get_twin().simulate(**req.model_dump())
