"""Generate the reference project's golden questions through DeepEval."""

from pathlib import Path
import sys

from deepeval.synthesizer.config import (
    ContextConstructionConfig,
    EvolutionConfig,
    FiltrationConfig,
)
from deepeval.synthesizer.synthesizer import Synthesizer
from deepeval.synthesizer.types import Evolution
from dotenv import load_dotenv

from src.aicredits_config import configure_aicredits
from src.config.parameter_config import params_config


# DeepEval's progress display includes Unicode symbols that the legacy
# Windows console encoding may not support when an API call fails.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(errors="replace")


ROOT_PATH = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_PATH / ".env")
configure_aicredits()

DOCS_PATH = ROOT_PATH / "data" / "processed"
GOLDENS_DIR = ROOT_PATH / "data" / "evaluation" / "goldens"
GOLDENS_DIR.mkdir(exist_ok=True, parents=True)
golden_params = params_config["golden_dataset"]


def get_docs_path(directory_path: Path) -> list[str]:
    if not directory_path.is_dir():
        raise FileNotFoundError(f"Transcript folder not found: {directory_path}")
    paths = sorted(directory_path.glob("*.txt"))
    if not paths:
        raise FileNotFoundError(f"No transcript .txt files found in {directory_path}")
    return [path.as_posix() for path in paths]


filtration_config = FiltrationConfig(
    synthetic_input_quality_threshold=golden_params["filtration"]["threshold"],
    max_quality_retries=golden_params["filtration"]["max_quality_retries"],
    critic_model=golden_params["filtration"]["critic_model"],
)

evolution_types = {
    "multicontext": Evolution.MULTICONTEXT,
    "concretizing": Evolution.CONCRETIZING,
    "constrained": Evolution.CONSTRAINED,
    "comparative": Evolution.COMPARATIVE,
}
evolution_config = EvolutionConfig(
    num_evolutions=golden_params["evolution"]["num_evolutions"],
    evolutions={
        evolution_types[name]: weight
        for name, weight in golden_params["evolution"]["types"].items()
    },
)

context_params = golden_params["context"]
context_config = ContextConstructionConfig(
    critic_model=context_params["critic_model"],
    max_contexts_per_document=context_params["max_contexts_per_document"],
    context_quality_threshold=context_params["quality_threshold"],
    max_retries=context_params["max_retries"],
    chunk_size=context_params["chunk_size"],
    chunk_overlap=context_params["chunk_overlap"],
)

synthesizer = Synthesizer(
    model=golden_params["dataset_model"],
    filtration_config=filtration_config,
    evolution_config=evolution_config,
    async_mode=False,
    max_concurrent=1,
)

document_paths = get_docs_path(DOCS_PATH)
print(f"Starting golden generation for {len(document_paths)} transcript files.")
print(
    "Configuration: up to "
    f"{context_params['max_contexts_per_document']} context(s) and "
    f"{golden_params['max_goldens_per_context']} golden(s) per context."
)
goldens = synthesizer.generate_goldens_from_docs(
    document_paths=document_paths,
    max_goldens_per_context=golden_params["max_goldens_per_context"],
    context_construction_config=context_config,
)
print(f"DeepEval generated {len(goldens)} goldens.")

output_path = synthesizer.save_as(
    file_type="json",
    directory=GOLDENS_DIR.as_posix(),
    file_name=golden_params["filename"],
)
print(f"Saved goldens to {output_path}.")
