from __future__ import annotations

from fastapi import APIRouter, Header, Query

from .context import AdminRouteContext, authorize
from .model_views import _group_model_overview


def create_router(context: AdminRouteContext) -> APIRouter:
    router = context.new_router()
    services = context.services
    versioned = context.versioned

    @router.get("/api/local-model")
    def local_model_status(authorization: str | None = Header(default=None)) -> dict[str, object]:
        authorize(authorization)
        runtime = services.local_model
        if runtime is None:
            return versioned("local-model", {"configured": False})
        snapshot = runtime.snapshot()
        health = services.llm_gateway.health_snapshot().get(runtime.profile.name, {}) if services.llm_gateway else {}
        settings = services.settings
        selected = (settings is not None
                    and settings.model_simple_chat_profile == runtime.profile.name)
        return versioned("local-model", {
            **snapshot, "configured": True,
            "simple_chat_selected": selected,
            "serving_simple_chat": bool(selected and snapshot["ready"] and health.get("status") != "open"),
            "circuit_state": health.get("status", "unknown"),
            "circuit_breaker_enabled": runtime.profile.circuit_breaker_enabled,
            "request_count": health.get("request_count", 0),
            "average_latency_ms": health.get("average_latency_ms"),
            "metrics_since": services.started_at,
        })

    @router.get("/api/usage")
    def usage(
        days: int = Query(default=14, ge=1, le=365),
        authorization: str | None = Header(default=None),
    ) -> dict[str, object]:
        authorize(authorization)
        if services.usage_store is None:
            return {"items": [], "configured": False}
        return {
            "items": services.usage_store.daily_summary(days=days),
            "configured": True,
        }

    @router.get("/api/group-models")
    def group_models(
        authorization: str | None = Header(default=None),
    ) -> dict[str, object]:
        authorize(authorization)
        return versioned(
            "groups",
            _group_model_overview(
                services.model_catalog,
                services.model_preferences,
                services.reasoning_preferences,
                services.message_ledger,
            ),
        )

    return router
