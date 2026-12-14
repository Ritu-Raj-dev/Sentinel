"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Centralized settings for SENTINEL backend and ML components."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "SENTINEL"
    app_env: str = "development"
    app_version: str = "1.0.0"
    log_level: str = "INFO"

    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    database_url: str = Field(default=f"sqlite:///{(PROJECT_ROOT / 'sentinel.db').as_posix()}")

    model_dir: str = Field(default=str(PROJECT_ROOT / "models"))
    reports_dir: str = Field(default=str(PROJECT_ROOT / "reports"))
    data_dir: str = Field(default=str(PROJECT_ROOT / "data"))

    default_prediction_mode: Literal["binary", "multiclass"] = "binary"
    max_upload_size_mb: int = 25
    max_batch_rows: int = 50000
    enable_demo_fallback: bool = True

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins safely."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def model_path(self) -> Path:
        """Resolve model artifact directory."""
        path = Path(self.model_dir)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @property
    def reports_path(self) -> Path:
        """Resolve reports directory."""
        path = Path(self.reports_dir)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @property
    def data_path(self) -> Path:
        """Resolve data directory."""
        path = Path(self.data_dir)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @property
    def max_upload_bytes(self) -> int:
        """Return max allowed CSV upload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
