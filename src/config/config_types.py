"""Strict types for the shared project settings in params.yaml."""

from pydantic import BaseModel, ConfigDict


class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ExperimentConfig(StrictConfig):
    name: str


class RagAppConfig(StrictConfig):
    prompt_name: str
    prompt_label: str
    llm: str
    embedding_model: str
    embedding_dimensions: int
    chunk_size: int
    chunk_overlap: int
    tokenizer_encoding: str
    collection_name: str
    search_type: str
    k: int
    contextual_compression: bool
    compression_llm: str


class FiltrationConfig(StrictConfig):
    threshold: float
    max_quality_retries: int
    critic_model: str


class EvolutionConfig(StrictConfig):
    num_evolutions: int
    types: dict[str, float]


class ContextConstructionConfig(StrictConfig):
    critic_model: str
    max_contexts_per_document: int
    quality_threshold: float
    max_retries: int
    chunk_size: int
    chunk_overlap: int


class GoldenDatasetConfig(StrictConfig):
    dataset_model: str
    max_goldens_per_context: int
    filename: str
    filtration: FiltrationConfig
    evolution: EvolutionConfig
    context: ContextConstructionConfig


class EvaluationDatasetConfig(StrictConfig):
    filename: str


class EvaluationConfig(StrictConfig):
    judge_model: str
    throttle_value: int
    max_concurrent: int
    results_dir: str
    report_dir: str


class Params(StrictConfig):
    experiment: ExperimentConfig
    rag_app: RagAppConfig
    golden_dataset: GoldenDatasetConfig
    evaluation_dataset: EvaluationDatasetConfig
    evaluation: EvaluationConfig
