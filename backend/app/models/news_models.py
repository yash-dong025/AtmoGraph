from datetime import datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class AnalyzeNewsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=1000)
    description: str = Field(default="", max_length=20000)
    source: str = Field(default="Submitted article", min_length=1, max_length=200)
    url: str = Field(default="", max_length=2048)
    source_type: Literal["manual", "rss", "mock"] = "manual"
    published_at: datetime | None = None
