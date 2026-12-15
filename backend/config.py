import os
import re
import secrets
from pathlib import Path
from urllib.parse import urlsplit
from dotenv import load_dotenv, find_dotenv
from pydantic import BaseModel

DEFAULT_GEMINI_MODEL_CHAIN = "gemini-4-hydrogen,gemini-3.8-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite"

# Load backend/.env strictly first, then fall back to find_dotenv() if needed
_BACKEND_ENV_PATH = Path(__file__).resolve().parent / ".env"
if _BACKEND_ENV_PATH.exists():
    load_dotenv(dotenv_path=_BACKEND_ENV_PATH)
else:
    load_dotenv(find_dotenv())


def parse_allowed_origins(value: str) -> list[str]:
    origins = [origin.strip() for origin in value.split(",") if origin.strip()]
    if any("*" in origin for origin in origins):
        raise ValueError("ALLOWED_ORIGINS must contain explicit origins, never wildcards")
    return origins


def default_cookie_secure() -> bool:
    app_base_url = os.getenv("APP_BASE_URL")
    origins = [app_base_url] if app_base_url else parse_allowed_origins(
        os.getenv("ALLOWED_ORIGINS", "http://localhost:3000")
    )
    return not all(
        urlsplit(origin).scheme == "http"
        and urlsplit(origin).hostname in {"localhost", "127.0.0.1", "::1"}
        for origin in origins
    )


class Settings(BaseModel):
    ALLOWED_ORIGINS: list[str] = parse_allowed_origins(
        os.getenv("ALLOWED_ORIGINS", "http://localhost:3000")
    )
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
    GEMINI_MODEL_CHAIN: str = os.getenv("GEMINI_MODEL_CHAIN", DEFAULT_GEMINI_MODEL_CHAIN)
    GEMINI_TIMEOUT_SECONDS: float = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "9.0"))
    GEMINI_MAX_RETRIES: int = int(os.getenv("GEMINI_MAX_RETRIES", "2"))
    AGRI_API_TIMEOUT_SECONDS: float = float(os.getenv("AGRI_API_TIMEOUT_SECONDS", "3.0"))
    EPPO_API_BASE_URL: str = os.getenv("EPPO_API_BASE_URL", "https://data.eppo.int/api/rest/1.0")
    EPPO_API_TOKEN: str = os.getenv("EPPO_API_TOKEN", "")
    DATAGOV_AGRI_API_URL: str = os.getenv("DATAGOV_AGRI_API_URL", "")
    DATAGOV_API_KEY: str = os.getenv("DATAGOV_API_KEY", "")
    TNAU_KVK_ADVISORY_URL: str = os.getenv("TNAU_KVK_ADVISORY_URL", "")
    GEMINI_DAILY_QUOTA_LIMIT: int = int(os.getenv("GEMINI_DAILY_QUOTA_LIMIT", "1000"))
    GEMINI_MINUTE_QUOTA_LIMIT: int = int(os.getenv("GEMINI_MINUTE_QUOTA_LIMIT", "60"))
    QUOTA_HIGH_WATER_RATIO: float = float(os.getenv("QUOTA_HIGH_WATER_RATIO", "0.85"))
    USER_DAILY_SCAN_LIMIT: int = int(os.getenv("USER_DAILY_SCAN_LIMIT", "20"))
    MAX_CONCURRENT_HEAVY_REQUESTS: int = int(os.getenv("MAX_CONCURRENT_HEAVY_REQUESTS", "3"))
    CIRCUIT_BREAKER_FAILURE_THRESHOLD: int = int(os.getenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "3"))
    CIRCUIT_BREAKER_COOLDOWN_SECONDS: float = float(os.getenv("CIRCUIT_BREAKER_COOLDOWN_SECONDS", "60.0"))
    COOKIE_SECURE: bool = os.getenv("COOKIE_SECURE", str(default_cookie_secure())).lower() in ("true", "1", "yes")
    FALLBACK_TOTAL_DEADLINE_SECONDS: float = float(os.getenv("FALLBACK_TOTAL_DEADLINE_SECONDS", "15.0"))
    JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY") or secrets.token_hex(32)


settings = Settings()


def get_gemini_model_chain() -> list[str]:
    """Resolve the active model chain, including the legacy single-model override."""
    chain_env = os.getenv("GEMINI_MODEL_CHAIN")
    if chain_env is not None:
        configured = chain_env
    elif "GEMINI_MODEL" in os.environ:
        configured = os.getenv("GEMINI_MODEL") or settings.GEMINI_MODEL
    else:
        configured = settings.GEMINI_MODEL_CHAIN

    models = list(dict.fromkeys(model.strip() for model in configured.split(",") if model.strip()))
    return models or [settings.GEMINI_MODEL]


def gemini_generation_config(model_name: str, temperature: float) -> dict[str, object]:
    """Build JSON output config, leaving Gemini 3.6+ and 4 sampling at provider defaults."""
    config: dict[str, object] = {"response_mime_type": "application/json"}
    version = re.match(r"^gemini-(\d+)\.(\d+)(?:-|$)", model_name)
    uses_provider_sampling_defaults = model_name.startswith("gemini-4-") or bool(
        version and (int(version.group(1)) > 3 or (int(version.group(1)) == 3 and int(version.group(2)) >= 6))
    )
    if not uses_provider_sampling_defaults:
        config["temperature"] = temperature
    return config


