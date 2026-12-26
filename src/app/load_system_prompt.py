"""Check that the configured Langfuse prompt can be fetched."""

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
        label=rag_params["prompt_label"],
    )

    print(f"Loaded prompt: {rag_params['prompt_name']}")
    print(f"Label: {rag_params['prompt_label']}")
    print(f"Version: {system_prompt.version}")
    langfuse.flush()


if __name__ == "__main__":
    check_system_prompt()
