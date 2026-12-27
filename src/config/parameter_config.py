"""Load and strictly validate the shared project settings."""

from pathlib import Path

import yaml
from pydantic import ValidationError

from src.config.config_types import Params


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = PROJECT_ROOT / "params.yaml"


def load_config(params_path: Path | str = PARAMS_PATH) -> Params:
    """Load a YAML file and return its validated Pydantic settings model."""
    params_path = Path(params_path)
    with params_path.open(encoding="utf-8") as file:
        params_data = yaml.safe_load(file)
    try:
        return Params.model_validate(params_data, strict=True)
    except ValidationError as error:
        raise ValueError(f"Invalid project settings in {params_path}:\n{error}") from error


def load_params(params_path: Path | str = PARAMS_PATH) -> dict:
    """Return validated settings as a dict for the existing application code."""
    return load_config(params_path).model_dump()


params_config = load_params()
