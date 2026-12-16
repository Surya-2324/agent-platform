"""Central, typed configuration loaded from environment variables / .env."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Absolute path to the project's .env, so it's found whatever folder we start in.
# parents[2]: config.py -> agent_platform -> src -> D:\agent-platform
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore")

    # --- LLM ---
    groq_api_key: SecretStr
    primary_model: str = "groq/openai/gpt-oss-120b"
    fallback_model: str = "groq/openai/gpt-oss-20b"

    # --- Database: admin login (setup, scripts) ---
    postgres_user: str = "agent"
    postgres_password: SecretStr
    postgres_db: str = "northwind"
    postgres_host: str = "localhost"
    postgres_port: int = 5432

    # --- Database: the agent's READ-ONLY login ---
    agent_db_user: str = "agent_reader"
    agent_db_password: SecretStr

    @field_validator("groq_api_key", "postgres_password", "agent_db_password")
    @classmethod
    def must_not_be_empty(cls, v: SecretStr) -> SecretStr:
        if not v.get_secret_value().strip():
            raise ValueError("must not be empty — set it in .env")
        return v

    def _url(self, user: str, password: SecretStr) -> str:
        return (
            f"postgresql://{user}:{password.get_secret_value()}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def database_url(self) -> str:
        """Admin connection: for setup scripts only, never for the agent."""
        return self._url(self.postgres_user, self.postgres_password)

    @property
    def agent_database_url(self) -> str:
        """Read-only connection: the ONLY one the agent's tools use."""
        return self._url(self.agent_db_user, self.agent_db_password)


@lru_cache
def get_settings() -> Settings:
    """Create settings once and reuse them everywhere."""
    return Settings()
