from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

BACKEND = Path(__file__).resolve().parents[2]
load_dotenv(BACKEND.parent / ".env")

DATABASE_URL = os.getenv("DATABASE_URL") or f"sqlite:///{(BACKEND / 'stocksynth.db').as_posix()}"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class NewsArticle(Base):
    __tablename__ = "news_articles"
    id: Mapped[int] = mapped_column(primary_key=True)
    headline: Mapped[str] = mapped_column(String(500))
    description: Mapped[str] = mapped_column(Text, default="")
    source: Mapped[str] = mapped_column(String(200), default="user input")
    url: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    published_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
    analyses: Mapped[list["Analysis"]] = relationship(back_populates="article")


class Analysis(Base):
    __tablename__ = "analyses"
    id: Mapped[int] = mapped_column(primary_key=True)
    article_id: Mapped[int] = mapped_column(ForeignKey("news_articles.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now, index=True)
    sentiment: Mapped[str] = mapped_column(String(20))
    sentiment_score: Mapped[float] = mapped_column(Float)
    news_category: Mapped[str] = mapped_column(String(60))
    topic_confidence: Mapped[float] = mapped_column(Float)
    result: Mapped[dict] = mapped_column(JSON)
    article: Mapped[NewsArticle] = relationship(back_populates="analyses")


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now, index=True)
    analysis_id: Mapped[int | None] = mapped_column(ForeignKey("analyses.id"), nullable=True)
    dataset: Mapped[str] = mapped_column(String(20))
    category: Mapped[str] = mapped_column(String(80))
    direction: Mapped[str] = mapped_column(String(20))
    total_30d: Mapped[float] = mapped_column(Float)
    result: Mapped[dict] = mapped_column(JSON)


class GenerationRun(Base):
    __tablename__ = "generation_runs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now, index=True)
    category: Mapped[str] = mapped_column(String(80))
    records: Mapped[int] = mapped_column(Integer)


class ModelInfo(Base):
    __tablename__ = "model_info"
    name: Mapped[str] = mapped_column(String(40), primary_key=True)
    trained_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
    state: Mapped[str] = mapped_column(String(20))
    summary: Mapped[dict] = mapped_column(JSON)


def init_db() -> None:
    Base.metadata.create_all(engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
