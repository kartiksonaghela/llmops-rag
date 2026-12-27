"""Print the latest RAG prompt version stored in Langfuse."""

from dotenv import load_dotenv
from langfuse import get_client

from src.config.parameter_config import PROJECT_ROOT, params_config


load_dotenv(PROJECT_ROOT / ".env")


def check_system_prompt() -> None:
    rag_params = params_config["rag_app"]
    langfuse = get_client()
    system_prompt = langfuse.get_prompt(
        name=rag_params["prompt_name"],
        type="text",
        label="latest",
    )

    print(system_prompt.version)
    print(system_prompt.prompt)
    print(system_prompt.config)
    print(system_prompt.labels)
    langfuse.flush()


if __name__ == "__main__":
    check_system_prompt()
