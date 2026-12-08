from __future__ import annotations

import os
from typing import Annotated, Literal

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Path, Query
from fastapi.responses import FileResponse
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, joinedload

from app.database.db import Analysis, GenerationRun, NewsArticle, Prediction, get_db
from app.models import scenarios
from app.schemas.requests import AnalyzeRequest, DemandRequest, GenerateRequest
from app.services import artifacts, forecasting, news_analysis, news_sources, synthetic
from app.services.news_rules import TOPICS
from app.services.text_features import clean_text

router = APIRouter(prefix="/api")
DB = Annotated[Session, Depends(get_db)]
Topic = Literal["inflation", "economy", "weather", "supply_chain", "product_launch", "festival",
                "transport", "consumer_trend", "general_retail"]
Provider = Literal["gdelt", "google_news", "newsapi"]


# ---------- news ----------
def _news(keyword, category, provider, limit):
    try:
        return news_sources.fetch(keyword, category, provider, limit)
    except news_sources.NewsError as exc:
        raise HTTPException(exc.status, str(exc))


@router.get("/news/latest")
def news_latest(category: Topic | None = None, provider: Provider = "gdelt",
                limit: Annotated[int, Query(ge=1, le=50)] = 25):
    return _news(None, category, provider, limit)


@router.get("/news/search")
def news_search(q: Annotated[str, Query(min_length=3, max_length=120)], category: Topic | None = None,
                provider: Provider = "gdelt", limit: Annotated[int, Query(ge=1, le=50)] = 25):
    return _news(q, category, provider, limit)


@router.get("/news/options")
def news_options():
    return {"categories": [{"code": k, "label": v} for k, v in TOPICS.items()],
            "newsapi_configured": bool(os.getenv("NEWSAPI_KEY", "").strip()),
            "providers": [{"code": "gdelt", "label": "GDELT (backup: Google News)"},
                          {"code": "google_news", "label": "Google News RSS"},
                          {"code": "newsapi", "label": "NewsAPI"}]}


@router.post("/news/analyze", status_code=201)
def news_analyze(body: AnalyzeRequest, db: DB):
    try:
        result = news_analysis.analyze(body.headline, body.article)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    art = NewsArticle(headline=result["headline"][:500], description=clean_text(body.article),
                      source=body.source or "user input", url=body.url, published_at=body.published_at)
    row = Analysis(article=art, sentiment=result["sentiment"]["label"],
                   sentiment_score=result["sentiment"]["score"], news_category=result["topic"]["label"],
                   topic_confidence=result["topic"]["confidence"], result=result)
    db.add(row)
    db.commit()
    return {"id": row.id, "created_at": row.created_at.isoformat() + "Z", **result}


# ---------- prediction ----------
@router.get("/predict/categories")
def predict_categories():
    return forecasting.categories()


@router.post("/predict/demand")
def predict_demand(body: DemandRequest, db: DB):
    analysis = None
    if body.analysis_id is not None:
        row = db.get(Analysis, body.analysis_id)
        if row is None:
            raise HTTPException(404, "That news analysis does not exist.")
        analysis = row.result
    try:
        out = forecasting.predict(body.dataset, body.category, analysis)
    except KeyError:
        raise HTTPException(404, f"Unknown category {body.category!r} for {body.dataset}.")
    except forecasting.Stale as exc:
        raise HTTPException(409, str(exc))
    slim = {k: out[k] for k in ("seven_day", "thirty_day", "direction", "news_scenario", "unit", "last_observed")}
    db.add(Prediction(analysis_id=body.analysis_id, dataset=body.dataset, category=out["category"],
                      direction=out["direction"]["label"], total_30d=out["thirty_day"]["total"], result=slim))
    db.commit()
    return out


# ---------- VAE ----------
@router.get("/vae/status")
def vae_status():
    tr = artifacts.read_json("vae_training.json")
    return {"status": artifacts.vae_status(),
            "training": {k: v for k, v in tr.items() if k != "history"} if tr else None,
            "categories": forecasting.CATEGORIES,
            "scenarios": [{"kind": k, "label": v["label"], "rule": v["rule"], "max_intensity": v["max_intensity"]}
                          for k, v in scenarios.SCENARIOS.items()],
            "max_restock": scenarios.MAX_RESTOCK}


@router.post("/vae/generate", status_code=201)
def vae_generate(body: GenerateRequest, db: DB):
    try:
        out = synthetic.run(body.category, body.records, body.seed,
                            body.scenario.model_dump() if body.scenario else None)
    except KeyError:
        raise HTTPException(404, f"Unknown category {body.category!r}.")
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    db.add(GenerationRun(id=out["id"], category=out["category"], records=body.records))
    db.commit()
    return out


@router.get("/vae/download/{run_id}")
def vae_download(run_id: Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]):
    path = artifacts.GENERATED / f"{run_id}.csv"
    if not path.exists():
        raise HTTPException(404, "This dataset is no longer stored. Generate it again.")
    return FileResponse(path, media_type="text/csv", filename=f"stocksynth_synthetic_{run_id[:8]}.csv")


# ---------- model / dashboard ----------
@router.get("/model/metrics")
def model_metrics(db: DB):
    return {"vae_status": artifacts.vae_status(), "vae_training": artifacts.read_json("vae_training.json"),
            "vae_evaluation": artifacts.read_json("vae_evaluation.json"),
            "forecasting": artifacts.read_json("forecaster_metrics.json"),
            "news_classifier": artifacts.read_json("news_metrics.json"),
            "data": artifacts.read_json("preprocess_summary.json", artifacts.PROCESSED),
            "categories": artifacts.read_json("category_check.json", artifacts.PROCESSED),
            "data_updates": (artifacts.read_json("update_log.json") or [])[-5:],
            "synthetic_generated_in_app": db.scalar(select(func.coalesce(func.sum(GenerationRun.records), 0))),
            "inventory_note": "Inventory in Online Retail II records is ESTIMATED: the dataset has no stock "
                              "quantities. Real US Census inventory/sales ratios are the estimation reference."}


@router.get("/dashboard/stats")
def dashboard_stats(db: DB):
    data = artifacts.read_json("preprocess_summary.json", artifacts.PROCESSED)
    fc = artifacts.read_json("forecaster_metrics.json")
    news = artifacts.read_json("news_metrics.json")
    trend, census_trend = [], []
    if data:
        weekly = artifacts.daily().sum(axis=1).resample("W-SUN").sum().iloc[1:-1]  # full weeks only
        trend = [{"date": str(d.date()), "units": float(v)} for d, v in weekly.items()]
        totals = artifacts.census().groupby("date")["sales_musd"].sum().tail(60)
        census_trend = [{"date": str(d.date()), "sales_musd": float(v)} for d, v in totals.items()]
    by_dir = dict(db.execute(select(Prediction.direction, func.count()).group_by(Prediction.direction)).all())
    acts = [{"type": "analysis", "time": a.created_at, "text": a.article.headline, "detail": a.news_category}
            for a in db.scalars(select(Analysis).options(joinedload(Analysis.article))
                                .order_by(Analysis.id.desc()).limit(6))]
    acts += [{"type": "forecast", "time": p.created_at, "text": p.category, "detail": p.direction}
             for p in db.scalars(select(Prediction).order_by(Prediction.id.desc()).limit(6))]
    acts += [{"type": "generation", "time": g.created_at, "text": g.category, "detail": f"{g.records:,} records"}
             for g in db.scalars(select(GenerationRun).order_by(GenerationRun.created_at.desc()).limit(6))]
    acts.sort(key=lambda a: a["time"], reverse=True)
    return {
        "transactions_analyzed": data["transactions_analyzed"] if data else None,
        "data_range": [data["date_min"], data["date_max"]] if data else None,
        "census_last_month": data["census_date_max"] if data else None,
        "synthetic_records": db.scalar(select(func.coalesce(func.sum(GenerationRun.records), 0))),
        "news_analyzed": db.scalar(select(func.count(Analysis.id))),
        "predictions": {"total": sum(by_dir.values()), "by_direction": by_dir},
        "sales_trend": trend, "census_trend": census_trend,
        "recent_activity": [{**a, "time": a["time"].isoformat() + "Z"} for a in acts[:8]],
        "models": {"vae": artifacts.vae_status(),
                   "forecaster": {"state": "trained" if fc else "not_trained", "trained_at": fc and fc["trained_at"]},
                   "news_classifier": {"state": "trained" if news else "not_trained",
                                       "trained_at": news and news["trained_at"]}},
    }


@router.get("/history")
def history(db: DB, limit: Annotated[int, Query(ge=1, le=100)] = 25, offset: Annotated[int, Query(ge=0)] = 0):
    rows = db.scalars(select(Analysis).options(joinedload(Analysis.article))
                      .order_by(Analysis.id.desc()).limit(limit).offset(offset)).all()
    preds: dict[int, list] = {}
    if rows:
        for p in db.scalars(select(Prediction).where(Prediction.analysis_id.in_([r.id for r in rows]))):
            preds.setdefault(p.analysis_id, []).append(
                {"category": p.category, "dataset": p.dataset, "direction": p.direction,
                 "created_at": p.created_at.isoformat() + "Z", **p.result})
    return {"total": db.scalar(select(func.count(Analysis.id))),
            "items": [{"id": r.id, "created_at": r.created_at.isoformat() + "Z", "headline": r.article.headline,
                       "description": r.article.description[:1000], "source": r.article.source, "url": r.article.url,
                       "published_at": r.article.published_at, "sentiment": r.sentiment,
                       "sentiment_score": r.sentiment_score, "news_category": r.news_category,
                       "topic_confidence": r.topic_confidence, "result": r.result,
                       "predictions": preds.get(r.id, [])} for r in rows]}


@router.get("/health")
def health(db: DB):
    db.execute(text("SELECT 1"))
    ready = {"vae": artifacts.vae_status()["model_file_present"],
             "forecaster": (artifacts.SAVED / "forecaster_monthly.json").exists(),
             "news_classifier": (artifacts.SAVED / "news_topic.joblib").exists()}
    return {"status": "ok" if all(ready.values()) else "degraded", "database": "ok", "models_ready": ready,
            "time": pd.Timestamp.now("UTC").isoformat()}
