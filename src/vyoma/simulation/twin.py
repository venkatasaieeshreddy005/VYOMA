"""Phase 7: VYOMA Logistics Digital Twin Simulator (Model-Grounded Monte Carlo)."""
from __future__ import annotations

from typing import Any
import numpy as np

from vyoma.risk_engine import VyomaRiskEngine

TRAFFIC_PROFILE: dict[str, dict[str, float]] = {
    "low": {"speed_mult": 0.85, "dist_eff": 0.90, "anomaly_detour": 1.6, "fail_mult": 0.85},
    "normal": {"speed_mult": 1.00, "dist_eff": 1.00, "anomaly_detour": 2.4, "fail_mult": 1.00},
    "high": {"speed_mult": 1.32, "dist_eff": 1.25, "anomaly_detour": 4.8, "fail_mult": 1.35},
    "severe": {"speed_mult": 1.65, "dist_eff": 1.50, "anomaly_detour": 7.5, "fail_mult": 1.75},
}

WEATHER_PROFILE: dict[str, dict[str, float]] = {
    "clear": {"svc_mult": 1.00, "sla_mult": 1.00, "fail_mult": 1.00, "revisit_add": 0.00},
    "rain": {"svc_mult": 1.25, "sla_mult": 1.30, "fail_mult": 1.45, "revisit_add": 0.06},
    "storm": {"svc_mult": 1.55, "sla_mult": 1.75, "fail_mult": 2.10, "revisit_add": 0.14},
    "heatwave": {"svc_mult": 1.15, "sla_mult": 1.18, "fail_mult": 1.20, "revisit_add": 0.03},
}


class LogisticsDigitalTwin:
    """Simulates fleet operations using VYOMA's 7 real champions + Monte Carlo uncertainty."""

    def __init__(self, risk_engine: VyomaRiskEngine) -> None:
        self.risk_engine = risk_engine

    def simulate(
        self,
        orders: int = 5000,
        agents: int = 400,
        traffic: str = "normal",
        weather: str = "clear",
        avg_distance_km: float = 4.2,
        shift_minutes: float = 480.0,
        sla_budget_min: float = 240.0,
        mc_runs: int = 200,
        seed: int = 2026,
    ) -> dict[str, Any]:
        t_key = traffic.lower() if traffic.lower() in TRAFFIC_PROFILE else "normal"
        w_key = weather.lower() if weather.lower() in WEATHER_PROFILE else "clear"
        tp, wp = TRAFFIC_PROFILE[t_key], WEATHER_PROFILE[w_key]

        orders = max(1, int(orders))
        agents = max(1, int(agents))
        orders_per_agent = orders / agents
        zones = max(1, round(orders / 85.0))
        orders_per_zone = orders / zones

        # Query VYOMA's real-data models for representative operating point
        order_f = {
            "distance_km": avg_distance_km * tp["dist_eff"],
            "accept_min_of_day": 660.0 if t_key in ("high", "severe") else 570.0,
            "courier_wave_size": min(80.0, orders_per_agent * 1.4),
            "courier_wave_aois": min(20.0, max(2.0, orders_per_agent * 0.25)),
            "aoi_wave_density": min(60.0, orders_per_zone * 0.35),
            "is_weekend": 0.0,
        }
        stop_f = {
            "pkg_count": 2.0 if orders_per_agent > 15 else 1.0,
            "has_time_window": 1.0 if t_key in ("high", "severe") else 0.0,
            "min_tw_hours": 2.0 if t_key in ("high", "severe") else 8.0,
            "route_stop_count": min(200.0, max(40.0, orders_per_agent * 6.0)),
            "hist_grid_fail_rate": 0.0092 * tp["fail_mult"] * wp["fail_mult"],
            "hist_zone_fail_rate": 0.0092 * tp["fail_mult"],
        }
        route_f = {
            "zone_revisit_rate": min(0.5, 0.04 + wp["revisit_add"] + max(0.0, (orders_per_agent - 12.0) * 0.008)),
            "zone_switch_per_stop": min(0.8, 0.14 + (0.12 if t_key in ("high", "severe") else 0.0)),
            "detour_spread_ratio": tp["anomaly_detour"],
            "km_per_stop": 0.45 * tp["dist_eff"],
            "max_hop_km": avg_distance_km * tp["dist_eff"],
            "hop_spike_ratio": 4.0 * tp["speed_mult"],
            "capacity_util": min(1.0, orders_per_agent / 18.0),
            "tw_stop_ratio": 0.25 if t_key in ("high", "severe") else 0.08,
        }
        demand_f = {
            "lag_1d_orders": orders_per_zone,
            "lag_7d_orders": orders_per_zone * 0.95,
            "rolling_7d_mean": orders_per_zone * 0.97,
            "ewm_7d_mean": orders_per_zone * 0.99,
            "month": 8.0,
        }
        returns_f = {
            "lag_1d_pickups": orders_per_zone * 0.22,
            "lag_7d_pickups": orders_per_zone * 0.21,
            "rolling_7d_mean": orders_per_zone * 0.215,
            "ewm_7d_mean": orders_per_zone * 0.22,
            "month": 8.0,
        }

        risk_out = self.risk_engine.assess_operational_risk(
            order_features=order_f,
            stop_features=stop_f,
            route_features=route_f,
            zone_demand_features=demand_f,
            zone_returns_features=returns_f,
            sla_budget_min=sla_budget_min,
            available_slot_capacity=max(20.0, (agents / zones) * 14.0),
        )

        # Model-grounded base rates
        base_tt = risk_out["models"]["travel_time"]["prediction"] * tp["speed_mult"]
        base_svc = risk_out["models"]["service_time"]["prediction"] * wp["svc_mult"]
        base_sla_p = float(np.clip(risk_out["models"]["sla_risk"]["probability"] * wp["sla_mult"] * tp["speed_mult"], 0.005, 0.95))
        base_fail_p = float(np.clip(risk_out["models"]["delivery_failure"]["probability"] * tp["fail_mult"] * wp["fail_mult"], 0.002, 0.50))
        ret_per_zone = risk_out["models"]["returns"]["prediction"]
        base_returns = max(0.0, ret_per_zone * zones)

        # Agent capacity model: travel stem + per-order inter-stop travel + service + return pickups
        inter_stop_min = max(4.5, (base_tt / 18.0))
        required_fleet_min = orders * (inter_stop_min + base_svc) + base_returns * (inter_stop_min * 0.7 + base_svc)
        available_fleet_min = agents * shift_minutes
        util_ratio = required_fleet_min / max(available_fleet_min, 1.0)

        # Congestion penalty when fleet utilization exceeds 85%
        overload_delay_add = max(0.0, (util_ratio - 0.85) * 0.65)
        eff_delay_p = float(np.clip(base_sla_p + overload_delay_add, 0.005, 0.98))

        # 200-run Monte Carlo for uncertainty bounds (95% CI)
        rng = np.random.default_rng(seed)
        delay_draws = rng.binomial(orders, np.clip(rng.normal(eff_delay_p, max(0.01, eff_delay_p * 0.12), mc_runs), 0.001, 0.99))
        fail_draws = rng.binomial(orders, np.clip(rng.normal(base_fail_p, max(0.002, base_fail_p * 0.18), mc_runs), 0.0005, 0.60))
        ret_draws = np.maximum(0.0, rng.normal(base_returns, max(5.0, base_returns * 0.08), mc_runs))

        # Blend model risk score with fleet saturation pressure
        sat_risk = min(100.0, max(0.0, (util_ratio - 0.50) / 0.60) * 100.0)
        twin_risk = round(float(np.clip(0.65 * risk_out["risk_score"] + 0.35 * sat_risk, 0.0, 100.0)), 1)
        tier = "CRITICAL" if twin_risk >= 75 else "HIGH" if twin_risk >= 55 else "MEDIUM" if twin_risk >= 30 else "LOW"

        # Compute exact extra agents needed to hold utilization <= 85%
        target_agents = int(np.ceil(required_fleet_min / (0.85 * shift_minutes)))
        extra_agents_needed = max(0, target_agents - agents)

        recommendations = list(risk_out["recommended_actions"])
        if extra_agents_needed > 0:
            recommendations.insert(0, f"Dispatch +{extra_agents_needed} flex agents (total {target_agents}) to reduce utilization from {util_ratio*100:.1f}% to <=85%.")

        return {
            "evidence_class": "MODEL_GROUNDED_MONTE_CARLO_SIMULATION",
            "scenario": {
                "orders": orders,
                "agents": agents,
                "traffic": t_key,
                "weather": w_key,
                "orders_per_agent": round(orders_per_agent, 2),
            },
            "expected_delays": int(round(float(np.mean(delay_draws)))),
            "expected_delay_rate_pct": round(float(np.mean(delay_draws)) / orders * 100.0, 2),
            "expected_delays_ci95": [int(np.percentile(delay_draws, 2.5)), int(np.percentile(delay_draws, 97.5))],
            "expected_failures": int(round(float(np.mean(fail_draws)))),
            "expected_failure_rate_pct": round(float(np.mean(fail_draws)) / orders * 100.0, 2),
            "expected_failures_ci95": [int(np.percentile(fail_draws, 2.5)), int(np.percentile(fail_draws, 97.5))],
            "expected_returns": int(round(float(np.mean(ret_draws)))),
            "agent_utilization_pct": round(util_ratio * 100.0, 1),
            "operational_risk_score": twin_risk,
            "risk_tier": tier,
            "extra_agents_recommended": extra_agents_needed,
            "top_reasons": risk_out["top_reasons"],
            "recommended_interventions": recommendations,
            "note": "Simulation combines 7 real-world trained ML models with Monte Carlo fleet dynamics; simulated interventions require A/B verification in live ops.",
        }
