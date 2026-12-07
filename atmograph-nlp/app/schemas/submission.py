"""Raw text submission is distinct from trusted, already-ingested RSS data."""
import re
from typing import Literal

from pydantic import ConfigDict, field_validator

from app.schemas.article import Article


class InvalidArticleIdentifier(ValueError):
    """An identifier cannot be addressed safely by the stored-article route."""


def validate_article_identifier(value: str, *, allow_empty: bool = False) -> str:
    """Keep explicit IDs reversible through one encoded URL path segment."""
    if allow_empty and value == "":
        return value
    if value in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9_.:'-]{1,128}", value):
        raise InvalidArticleIdentifier(
            "article_id must use letters, digits, underscore, dot, colon, apostrophe or hyphen; "
            "'.' and '..' are not permitted."
        )
    return value


class SubmittedArticle(Article):
    """Clients may submit manual/mock text, but cannot claim RSS ingestion."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)
    source_type: Literal["manual", "mock"] = "manual"

    @field_validator("article_id")
    @classmethod
    def addressable_identifier(cls, value: str) -> str:
        # The inherited Article model derives a safe content ID after this
        # validator when the client leaves the identifier empty.
        return validate_article_identifier(value, allow_empty=True)
