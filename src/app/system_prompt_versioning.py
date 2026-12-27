"""Create a version of the RAG system prompt in Langfuse."""

from dotenv import load_dotenv
from langfuse import get_client

from src.config.parameter_config import PROJECT_ROOT, params_config


load_dotenv(PROJECT_ROOT / ".env")


def create_system_prompt() -> None:
    rag_params = params_config["rag_app"]
    system_prompt_text = """You are an assistant. Answer each question using the transcript context and your general knowledge. If the context does not have a clear answer, make a likely guess. Include a thorough response with any related details."""

    langfuse = get_client()
    created_prompt = langfuse.create_prompt(
        name=rag_params["prompt_name"],
        type="text",
        prompt=system_prompt_text,
        labels=[rag_params["prompt_label"]],
        config={
            "chat_model": rag_params["llm"],
            "embedding_model": rag_params["embedding_model"],
            "embedding_dimensions": rag_params["embedding_dimensions"],
            "chunk_size": rag_params["chunk_size"],
            "chunk_overlap": rag_params["chunk_overlap"],
            "retrieved_passages": rag_params["k"],
        },
    )

    print(f"Created Langfuse prompt: {created_prompt.name}")
    print(f"Version: {created_prompt.version}")
    print(f"Labels: {created_prompt.labels}")
    langfuse.flush()


if __name__ == "__main__":
    create_system_prompt()
