"""Check the AICredits clients used by the RAG and DeepEval pipelines."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from deepeval.models import OpenAIEmbeddingModel, OpenAIModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel
from src.aicredits_config import configure_aicredits


load_dotenv(ROOT / ".env")


class SmokeReply(BaseModel):
    status: str


def main() -> int:
    api_key = os.getenv("AICREDITS_API_KEY")
    if not api_key:
        print("AICREDITS_API_KEY is missing from .env. Add it, then rerun this check.")
        return 2

    configure_aicredits()
    chat_model = os.getenv("AICREDITS_CHAT_MODEL", "openai/gpt-5-mini")
    embedding_model = os.getenv(
        "AICREDITS_EMBEDDING_MODEL", "openai/text-embedding-3-small"
    )
    evaluation_model = os.getenv(
        "AICREDITS_EVALUATION_MODEL", "openai/gpt-5.4-mini"
    ).removeprefix("openai/")
    # DeepEval and LangChain accept OpenAI model names without the provider prefix.
    deepeval_chat_model = chat_model.removeprefix("openai/")
    deepeval_embedding_model = embedding_model.removeprefix("openai/")

    print(f"Checking DeepEval structured chat: {evaluation_model}")
    try:
        deepeval_chat = OpenAIModel(model=evaluation_model)
        reply, _ = deepeval_chat.generate(
            "Return status=OK.", schema=SmokeReply
        )
        print(f"DeepEval structured chat succeeded: status={reply.status}.")
    except Exception as exc:
        print(f"DeepEval structured chat failed ({type(exc).__name__}): {exc}")
        return 1

    print(f"Checking DeepEval embedding adapter: {embedding_model}")
    try:
        embedder = OpenAIEmbeddingModel(model=deepeval_embedding_model)
        vector = embedder.embed_text("Small compatibility check for transcript search.")
        print(f"DeepEval embedding succeeded: {len(vector)} dimensions.")
    except Exception as exc:
        print(f"DeepEval embedding failed ({type(exc).__name__}): {exc}")
        return 1

    print(f"Checking LangChain chat client: {deepeval_chat_model}")
    try:
        response = ChatOpenAI(model=deepeval_chat_model).invoke("Reply with OK.")
        print(f"LangChain chat succeeded: {str(response.content).strip()}")
    except Exception as exc:
        print(f"LangChain chat failed ({type(exc).__name__}): {exc}")
        return 1

    print("Checking LangChain embeddings at the RAG workflow's 1024 dimensions.")
    try:
        vector = OpenAIEmbeddings(
            model=deepeval_embedding_model,
            dimensions=1024,
        ).embed_query("Small compatibility check for RAG retrieval.")
        print(f"LangChain embedding succeeded: {len(vector)} dimensions.")
    except Exception as exc:
        print(f"LangChain embedding failed ({type(exc).__name__}): {exc}")
        return 1

    print("AICredits DeepEval and LangChain compatibility checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
