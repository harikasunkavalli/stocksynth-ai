from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    headline: str = Field(default="", max_length=500)
    article: str = Field(default="", max_length=30_000)
    source: str = Field(default="user input", max_length=200)
    url: str | None = Field(default=None, max_length=1000, pattern=r"^https?://")
    published_at: str | None = Field(default=None, max_length=40)

    @model_validator(mode="after")
    def needs_text(self):
        if len(self.headline) + len(self.article) < 10:
            raise ValueError("Enter a headline or article of at least 10 characters.")
        return self


class DemandRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: Literal["census", "online_retail"] = "census"
    category: str = Field(min_length=1, max_length=80)
    analysis_id: int | None = Field(default=None, ge=1)


class ScenarioRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["none", "launch", "disruption", "seasonal"] = "none"
    start_week: int = Field(default=10, ge=1, le=52)
    duration_weeks: int = Field(default=6, ge=1, le=12)
    intensity: float = Field(default=0.5, gt=0, le=3.0)  # 0.5 = 50%
    restock: float = Field(default=0.0, ge=0, le=3.0)  # launch only: extra stock as a share of baseline inventory


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: str | None = Field(default=None, max_length=80)
    records: int = Field(default=500, ge=10, le=20_000)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    scenario: ScenarioRequest | None = None
