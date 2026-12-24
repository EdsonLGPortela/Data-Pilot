"""Centralized configuration for the OpenRouter integration."""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "openrouter/free"


@dataclass(frozen=True)
class OpenRouterConfig:
    api_key: str = field(repr=False)
    base_url: str = DEFAULT_OPENROUTER_BASE_URL
    model: str = DEFAULT_OPENROUTER_MODEL


def get_openrouter_config() -> OpenRouterConfig:
    """Load OpenRouter settings and require a non-empty API key."""
    load_dotenv(override=False)

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "A variável OPENROUTER_API_KEY não está configurada. "
            "Defina-a no ambiente ou no arquivo .env."
        )

    base_url = os.getenv("OPENROUTER_BASE_URL", "").strip()
    model = os.getenv("OPENROUTER_MODEL", "").strip()
    return OpenRouterConfig(
        api_key=api_key,
        base_url=base_url or DEFAULT_OPENROUTER_BASE_URL,
        model=model or DEFAULT_OPENROUTER_MODEL,
    )
