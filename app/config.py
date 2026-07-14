
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # LLM Provider (LiteLLM -> Z.ai)
    LLM_MODEL: str = "openai/glm-4.7"
    ZAI_API_KEY: str = ""
    ZAI_API_BASE: str = "https://api.z.ai/api/paas/v4"
    LLM_TEMPERATURE: float = 0.3

    # Workflow behavior
    MAX_JUDGE_RETRIES: int = 3

    # Logging
    LOG_LEVEL: str = "INFO"

    # Storage
    SESSION_STORAGE_DIR: str = "data/sessions"
    FAQ_FILE_PATH: str = "app/data/faqs.json"

    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # Streamlit
    BACKEND_URL: str = "http://localhost:8000"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
