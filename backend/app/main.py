"""StockSynth AI API. Run from backend/:  python -m uvicorn app.main:app --port 8000"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.database.db import BACKEND, ModelInfo, SessionLocal, init_db
from app.routes.api import router
from app.services import artifacts

(BACKEND / "logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                    handlers=[logging.StreamHandler(),
                              RotatingFileHandler(BACKEND / "logs" / "app.log", maxBytes=1_000_000,
                                                  backupCount=2, encoding="utf-8")])
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("stocksynth")


def record_models() -> None:
    """Copy the current training results into the model_info table."""
    tr, fc, nw = (artifacts.read_json(n) for n in
                  ("vae_training.json", "forecaster_metrics.json", "news_metrics.json"))
    rows = [
        ModelInfo(name="vae", trained_at=tr and tr["trained_at"], state=artifacts.vae_status()["state"],
                  summary={k: tr[k] for k in ("best_epoch", "best_val_loss", "rows", "parameters")} if tr else {}),
        ModelInfo(name="forecaster", trained_at=fc and fc["trained_at"], state="trained" if fc else "not_trained",
                  summary={k: fc[k]["metrics"] for k in ("daily", "monthly")} if fc else {}),
        ModelInfo(name="news_classifier", trained_at=nw and nw["trained_at"],
                  state="trained" if nw else "not_trained",
                  summary={k: nw[k] for k in ("test_accuracy", "test_accuracy_95ci", "rows")} if nw else {}),
    ]
    with SessionLocal() as db:
        for r in rows:
            db.merge(r)
        db.commit()


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    record_models()
    log.info("StockSynth AI API started")
    yield


app = FastAPI(title="StockSynth AI", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()],
    allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    log.info("%s %s %d %.0fms", request.method, request.url.path, response.status_code,
             1000 * (time.perf_counter() - t0))
    return response


@app.exception_handler(artifacts.NotReady)
async def not_ready(_: Request, exc: artifacts.NotReady):
    return JSONResponse({"detail": str(exc)}, status_code=503)


@app.exception_handler(RequestValidationError)
async def invalid(_: Request, exc: RequestValidationError):
    errors = [{"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"]} for e in exc.errors()]
    first = errors[0]
    msg = first["message"].removeprefix("Value error, ")
    return JSONResponse({"detail": f"{first['field']}: {msg}" if first["field"] else msg, "errors": errors},
                        status_code=422)


@app.exception_handler(Exception)
async def crashed(request: Request, exc: Exception):
    log.exception("Unhandled error on %s", request.url.path, exc_info=exc)
    return JSONResponse({"detail": "Something went wrong on the server. See backend/logs/app.log."}, status_code=500)


app.include_router(router)

# In production the built website is served from the same address as the API.
_dist = BACKEND.parent / "frontend" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="site")
