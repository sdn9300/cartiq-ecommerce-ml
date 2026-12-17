"""CartIQ FastAPI application factory and production ASGI entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from api.routes.health import router as health_router
from api.routes.predict import router as predict_router
from api.routes.recommend import router as recommend_router
from src.inference.service import CartIQModelService


def create_app(
    models_root: Path | None = None,
    catalog_parquet: Path | None = None,
    monitor_log_path: Path | None = None,
    fail_on_missing_artifacts: bool = False,
) -> FastAPI:
    """Create and configure the CartIQ FastAPI application."""
    project_root = Path(__file__).resolve().parents[1]
    resolved_models = models_root or (project_root / "models")
    resolved_catalog = catalog_parquet or (project_root / "data" / "silver" / "full" / "dim_product.parquet")
    resolved_log = monitor_log_path or (project_root / "logs" / "inference_events.jsonl")

    service = CartIQModelService(
        models_root=resolved_models,
        catalog_parquet=resolved_catalog,
        monitor_log_path=resolved_log,
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        service.load()
        if fail_on_missing_artifacts and not service.is_ready:
            raise RuntimeError(f"CartIQ startup aborted; model errors: {service.load_errors}")
        yield

    app = FastAPI(
        title="CartIQ Inference API",
        description="Session-based purchase intent prediction and hybrid product recommendation API.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.model_service = service
    app.include_router(health_router)
    app.include_router(predict_router)
    app.include_router(recommend_router)
    return app


app = create_app()
