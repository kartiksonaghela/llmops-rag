"""Expose the AICredits key and endpoint through OpenAI client settings."""

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def configure_aicredits() -> None:
    """Configure the OpenAI SDK and LangChain clients for AICredits."""
    api_key = os.getenv("AICREDITS_API_KEY")
    if not api_key:
        raise RuntimeError("AICREDITS_API_KEY is missing from the project .env file.")

    base_url = os.getenv("AICREDITS_BASE_URL", "https://api.aicredits.in/v1")
    os.environ["OPENAI_API_KEY"] = api_key
    os.environ["OPENAI_BASE_URL"] = base_url
    os.environ["OPENAI_API_BASE"] = base_url
