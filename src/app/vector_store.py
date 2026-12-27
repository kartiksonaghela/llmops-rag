"""Open the Chroma collection and upsert only new or changed transcript chunks."""

import hashlib

from langchain_chroma import Chroma
from langchain_classic.retrievers.contextual_compression import (
    ContextualCompressionRetriever,
)
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.app.clients import REPO_ROOT, app_params, logger

PROCESSED_TRANSCRIPTS_DIR = REPO_ROOT / "data" / "processed"
VECTOR_STORE_DIR = REPO_ROOT / "saved-embeddings"
CHROMA_UPSERT_BATCH_SIZE = 1000

embedder = OpenAIEmbeddings(
    model=app_params.embedding_model,
    dimensions=app_params.embedding_dimensions,
)

chunk_size = app_params.chunk_size
chunk_overlap = app_params.chunk_overlap

logger.info("Chunk Size: %s", chunk_size)
logger.info("Chunk Overlap: %s", chunk_overlap)
logger.info("Embedding Dimensions: %s", app_params.embedding_dimensions)

# Opening the collection does not read transcripts or call the embedding API.
vs = Chroma(
    collection_name=app_params.collection_name,
    embedding_function=embedder,
    persist_directory=VECTOR_STORE_DIR.as_posix(),
)


def get_retriever():
    retriever = vs.as_retriever(
        search_type=app_params.search_type,
        search_kwargs={"k": app_params.k},
    )
    if app_params.contextual_compression:
        compressor = LLMChainExtractor.from_llm(
            ChatOpenAI(model=app_params.compression_llm, temperature=0)
        )
        return ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=retriever,
        )
    return retriever


def chunk_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


def upsert_documents(chunk_size: int, chunk_overlap: int) -> dict:
    """Add only transcript chunks that are new or whose content changed."""
    chunker = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=app_params.tokenizer_encoding,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    files = sorted(PROCESSED_TRANSCRIPTS_DIR.glob("*.txt"))
    skipped_files: list[str] = []
    to_embed_chunks: list[Document] = []
    to_embed_ids: list[str] = []

    for file_path in files:
        try:
            text = file_path.read_text(encoding="utf-8")
        except OSError as error:
            logger.warning("Could not read %s: %s", file_path.name, error)
            skipped_files.append(file_path.name)
            continue

        chunks = chunker.split_documents(
            [Document(page_content=text, metadata={"source": file_path.name})]
        )
        if not chunks:
            skipped_files.append(file_path.name)
            continue

        candidate_ids = [f"{file_path.name}::{index}" for index in range(len(chunks))]
        existing = vs.get(ids=candidate_ids, include=["metadatas"])
        existing_hash_by_id = {
            chunk_id: (metadata or {}).get("chunk_hash")
            for chunk_id, metadata in zip(existing["ids"], existing["metadatas"])
        }

        for chunk_id, chunk in zip(candidate_ids, chunks):
            new_hash = chunk_hash(chunk.page_content)
            if existing_hash_by_id.get(chunk_id) == new_hash:
                continue
            chunk.metadata["chunk_hash"] = new_hash
            to_embed_chunks.append(chunk)
            to_embed_ids.append(chunk_id)

    if to_embed_chunks:
        total_chunks = len(to_embed_chunks)
        total_batches = (total_chunks + CHROMA_UPSERT_BATCH_SIZE - 1) // CHROMA_UPSERT_BATCH_SIZE
        for batch_number, start in enumerate(
            range(0, total_chunks, CHROMA_UPSERT_BATCH_SIZE), start=1
        ):
            end = start + CHROMA_UPSERT_BATCH_SIZE
            vs.add_documents(to_embed_chunks[start:end], ids=to_embed_ids[start:end])
            logger.info(
                "Upserted Chroma batch %s/%s (%s/%s chunks)",
                batch_number,
                total_batches,
                min(end, total_chunks),
                total_chunks,
            )

    logger.info(
        "Transcript upsert: scanned %s files, embedded %s new/changed chunks, "
        "%s files unreadable/empty",
        len(files),
        len(to_embed_chunks),
        len(skipped_files),
    )
    return {
        "files_scanned": len(files),
        "files_ingested": len(files) - len(skipped_files),
        "chunks_added": len(to_embed_chunks),
        "skipped_files": skipped_files,
    }
