"""Rebuild the local Chroma collection from processed transcripts for CI use."""

import shutil
from pathlib import Path

from src.config.parameter_config import params_config


def main() -> None:
    """Remove stored vectors and re-index processed transcript chunks."""
    project_root = Path(__file__).resolve().parents[2]
    vector_store_dir = project_root / "saved-embeddings"
    processed_transcripts_dir = project_root / "data" / "processed"
    print(f"Removing vector store at {vector_store_dir}...")
    if vector_store_dir.exists():
        shutil.rmtree(vector_store_dir)
    # Import after deletion so Chroma opens a fresh collection on the clean path.
    from src.app.vector_store import upsert_documents

    print(f"Indexing processed transcripts from {processed_transcripts_dir}...")
    outcome = upsert_documents(
        chunk_size=params_config["rag_app"]["chunk_size"],
        chunk_overlap=params_config["rag_app"]["chunk_overlap"],
    )
    print(f"Vector store rebuild complete: {outcome}")


if __name__ == "__main__":
    main()
