"""Move the staging label to the latest Langfuse prompt version."""

from dotenv import load_dotenv
from langfuse import get_client

from src.config.parameter_config import PROJECT_ROOT, params_config


load_dotenv(PROJECT_ROOT / ".env")


def update_staging_label() -> None:
    rag_params = params_config["rag_app"]
    langfuse = get_client()
    latest_prompt = langfuse.get_prompt(
        name=rag_params["prompt_name"],
        type="text",
        label="latest",
    )
    langfuse.update_prompt(
        name=rag_params["prompt_name"],
        version=latest_prompt.version,
        new_labels=[rag_params["prompt_label"]],
    )

    print(
        f"Moved label '{rag_params['prompt_label']}' to prompt version "
        f"{latest_prompt.version}."
    )
    langfuse.flush()


if __name__ == "__main__":
    update_staging_label()
