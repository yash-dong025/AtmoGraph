"""Requests and validated HTTP contracts at the NLP trust boundary."""
from datetime import datetime
import hashlib
import html
from html.parser import HTMLParser
import re
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AnalyzeNewsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=1000)
    description: str = Field(default="", max_length=20000)
    source: str = Field(default="Submitted article", min_length=1, max_length=200)
    url: str = Field(default="", max_length=2048)
    source_type: Literal["manual", "mock"] = "manual"
    published_at: datetime | None = None


def article_content_hash(title: str, description: str) -> str:
    """Mirror the documented NLP content identity, not its extraction pipeline."""
    content = " ".join(title.split()).casefold() + "\n" + " ".join(description.split()).casefold()
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def submitted_content_hash(title: str, description: str) -> str:
    """Bind submitted text to NLP's documented HTML-normalized content identity."""
    class TextExtractor(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.parts = []
            self.skip_depth = 0

        def handle_starttag(self, tag, attrs):
            if tag.lower() in {"script", "style"}:
                self.skip_depth += 1

        def handle_endtag(self, tag):
            if tag.lower() in {"script", "style"} and self.skip_depth:
                self.skip_depth -= 1

        def handle_data(self, data):
            if not self.skip_depth:
                self.parts.append(data)

    def plain_text(value):
        parser = TextExtractor()
        parser.feed(value)
        parser.close()
        return html.unescape(" ".join(parser.parts))

    return article_content_hash(plain_text(title), plain_text(description))


def require_timestamp(value):
    if value is None:
        return value
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("Upstream timestamps must be ISO datetime strings with a timezone") from exc
    if not isinstance(value, datetime):
        raise ValueError("Upstream timestamps must be ISO strings or datetime values")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Upstream timestamps must include a timezone")
    return value


def require_article_id(value):
    """Use the same path-safe explicit identifier grammar as NLP storage."""
    if not isinstance(value, str) or value in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9_.:'-]{1,128}", value):
        raise ValueError("article_id must be a path-safe stored identifier of at most 128 characters")
    return value


class UpstreamArticle(BaseModel):
    model_config = ConfigDict(extra="forbid")
    article_id: str = Field(strict=True, min_length=1, max_length=128)
    title: str = Field(strict=True, min_length=1, max_length=1000)
    description: str = Field(strict=True, max_length=200000)
    source: str = Field(strict=True, min_length=1, max_length=200)
    url: str = Field(strict=True, max_length=2048)
    published_at: datetime | None = None
    author: str | None = None
    source_type: Literal["manual", "rss", "mock"]
    content_hash: str = Field(strict=True, pattern=r"^[0-9a-f]{64}$")
    ingested_at: datetime

    _timestamp_types = field_validator("published_at", "ingested_at", mode="before")(require_timestamp)
    _identifier = field_validator("article_id")(require_article_id)

    @model_validator(mode="after")
    def valid_content_identity(self):
        if not all(value.strip() for value in (self.article_id, self.title, self.source)):
            raise ValueError("Article identity, title and source must not be whitespace")
        if self.content_hash != article_content_hash(self.title, self.description):
            raise ValueError("Article content_hash does not match its text")
        if self.ingested_at.tzinfo is None or (self.published_at and self.published_at.tzinfo is None):
            raise ValueError("Article timestamps must include a timezone")
        return self


class UpstreamEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    article_id: str = Field(strict=True, min_length=1, max_length=128)
    text: str = Field(strict=True, min_length=1, max_length=2000)
    normalized_name: str = Field(strict=True, min_length=1, max_length=2000)
    entity_type: Literal["COMPANY", "ORGANIZATION", "COUNTRY", "LOCATION", "PORT", "FACILITY", "PRODUCT", "MATERIAL", "INDUSTRY", "PERSON", "DATE"]
    source_field: Literal["title", "description"]
    start_char: int = Field(strict=True, ge=0)
    end_char: int = Field(strict=True, ge=1)
    extraction_method: Literal["spacy", "rule"]
    raw_label: str | None = None

    @field_validator("normalized_name", "text")
    @classmethod
    def nonblank_text(cls, value):
        if not value.strip():
            raise ValueError("Entity text and normalized name must not be whitespace")
        return value


class UpstreamAnnotation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    article_id: str = Field(strict=True, min_length=1, max_length=128)
    title: str = Field(strict=True, min_length=1, max_length=1000)
    source_type: Literal["manual", "rss", "mock"]
    model_name: str = Field(strict=True, min_length=1, max_length=200)
    extracted_at: datetime
    entity_count: int = Field(strict=True, ge=0)
    entities: list[UpstreamEntity]

    _timestamp_types = field_validator("extracted_at", mode="before")(require_timestamp)


class UpstreamAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    article: UpstreamArticle
    annotation: UpstreamAnnotation

    @model_validator(mode="after")
    def consistent_annotation(self):
        article, annotation = self.article, self.annotation
        if (
            annotation.article_id != article.article_id
            or annotation.title != article.title
            or annotation.source_type != article.source_type
            or annotation.entity_count != len(annotation.entities)
            or annotation.extracted_at.tzinfo is None
        ):
            raise ValueError("Article and annotation metadata disagree")
        for entity in annotation.entities:
            text = getattr(article, entity.source_field)
            if (
                entity.article_id != article.article_id
                or entity.end_char <= entity.start_char
                or entity.end_char > len(text)
                or text[entity.start_char:entity.end_char] != entity.text
            ):
                raise ValueError("Entity offsets or article identity do not match source text")
        return self


class RecentAnalysisCounts(BaseModel):
    requested: int = Field(ge=0, le=10)
    analyzed: int = Field(ge=0, le=10)
    failed: int = Field(ge=0, le=10)
    deferred: int = Field(ge=0, le=10)
    signals_detected: int = Field(ge=0)

    @model_validator(mode="after")
    def complete_accounting(self):
        if self.requested != self.analyzed + self.failed + self.deferred:
            raise ValueError("Recent analysis counts must account for every requested article")
        return self


class RecentAnalysisError(BaseModel):
    article_id: str
    status_code: int
    message: str


class RecentNewsAnalysis(BaseModel):
    status: Literal["success", "partial", "failed"]
    analysis: RecentAnalysisCounts
    finished_at: datetime
    cached: bool
    errors: list[RecentAnalysisError]
    warnings: list[str]
