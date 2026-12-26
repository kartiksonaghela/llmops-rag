"""Load the shared project and experiment settings."""

from pathlib import Path

import yaml
from pydantic import ValidationError

from src.config.config_types import Params


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = PROJECT_ROOT / "params.yaml"


def load_params() -> dict:
    with PARAMS_PATH.open(encoding="utf-8") as file:
        params_data = yaml.safe_load(file)
    try:
        validated_params = Params.model_validate(params_data, strict=True)
    except ValidationError as error:
        raise ValueError(f"Invalid project settings in {PARAMS_PATH}:\n{error}") from error
    return validated_params.model_dump()


params_config = load_params()
