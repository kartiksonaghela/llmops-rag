"""Shared RAG model client, settings, and logger."""

from logging import Formatter, INFO, StreamHandler, getLogger
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from src.aicredits_config import configure_aicredits
from src.config.parameter_config import PROJECT_ROOT, params_config

load_dotenv(PROJECT_ROOT / ".env")
configure_aicredits()

app_params = SimpleNamespace(**params_config["rag_app"])
REPO_ROOT = Path(__file__).resolve().parents[2]

logger = getLogger(name="Rag App")
if not logger.handlers:
    handler = StreamHandler()
    handler.setFormatter(
        Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    logger.addHandler(handler)
logger.setLevel(INFO)
logger.propagate = False

llm = ChatOpenAI(model=app_params.llm, temperature=0)
