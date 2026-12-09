from functools import lru_cache
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "AtmoGraph Member 1 Backend"
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = ""
    NEO4J_DATABASE: str = "neo4j"
    CORS_ORIGINS: str = "http://localhost:5173,http://localhost:3000"
    NLP_BASE_URL: str = "http://127.0.0.1:8011"
    SEC_CONTACT_EMAIL: str = Field(default="", repr=False)
    LIVE_MONITOR_ENABLED: bool = False
    LIVE_RSS_INTERVAL_SECONDS: int = Field(default=300, ge=60, le=86400)
    LIVE_SEC_INTERVAL_SECONDS: int = Field(default=900, ge=300, le=86400)
    LIVE_SEC_CIKS: str = "320193,1730168,1046179,1045810,2488"
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def allowed_origins(self) -> list[str]:
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @field_validator("LIVE_SEC_CIKS")
    @classmethod
    def valid_sec_watchlist(cls, value: str) -> str:
        import re
        values = [item.strip() for item in value.split(",")]
        if (not 1 <= len(values) <= 5 or any(not re.fullmatch(r"[0-9]{1,10}", item) or int(item) == 0 for item in values)):
            raise ValueError("LIVE_SEC_CIKS requires 1 to 5 nonzero SEC identifiers")
        canonical = [item.zfill(10) for item in values]
        if len(set(canonical)) != len(canonical):
            raise ValueError("LIVE_SEC_CIKS must not contain duplicate identifiers")
        return ",".join(canonical)


@lru_cache
def get_settings() -> Settings:
    return Settings()
