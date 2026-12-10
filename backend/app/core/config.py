from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql+psycopg://automl:automl_dev_password@localhost:5432/automl"
    artifact_dir: Path = Path("./data/artifacts")

    max_upload_mb: int = 1024
    max_rows: int = 500_000
    max_columns: int = 1000
    max_onehot_categories: int = 50
    max_preprocessed_mb: int = 256
    image_grid_size: int = 16
    image_foreground_crop: bool = True
    image_preserve_aspect_ratio: bool = True
    image_center_on_canvas: bool = True
    image_canonicalize_polarity: bool = True
    image_exclude_grid_dots: bool = True
    image_extract_hog: bool = True

    api_host: str = "127.0.0.1"
    api_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    log_level: str = "INFO"

    default_test_size: float = 0.2
    default_val_size: float = 0.2
    default_random_seed: int = 42

    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-sonnet-latest"

    max_candidates_per_run: int = 20
    max_tuning_trials: int = 100
    max_llm_calls: int = 50
    max_wall_clock_seconds: int = 3600
    min_baseline_improvement: float = 0.005
    max_corrective_retries: int = 1
    max_unproductive_steps: int = 2
    max_worker_memory_mb: int = 2048
    worker_poll_interval_seconds: float = 1.0

    mlflow_tracking_uri: str = ""

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


settings = Settings()
