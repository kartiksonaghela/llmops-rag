"""RAG graph that validates inputs, retrieved context, and generated answers."""

import asyncio
from logging import Formatter, INFO, StreamHandler, getLogger
from typing import Literal, TypedDict

from guardrails.errors import ValidationError
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langfuse import get_client
from langgraph.graph import END, START, StateGraph
from openai import ContentFilterFinishReasonError

from src.app.clients import app_params, llm
from src.app.guardrails import validate_input, validate_output, validate_retrieval
from src.app.vector_store import get_retriever

logger = getLogger(name="rag app with guardrails")
if not logger.handlers:
    handler = StreamHandler()
    handler.setFormatter(
        Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    logger.addHandler(handler)
logger.setLevel(INFO)
logger.propagate = False

langfuse = get_client()
system_prompt = langfuse.get_prompt(
    name=app_params.prompt_name,
    type="text",
    label=app_params.prompt_label,
)

CRITICAL_FALLBACK_MESSAGE = (
    "Something went wrong while processing your request and it could not be "
    "completed safely. Please try again in a moment."
)
SOFT_FALLBACK_MESSAGE = (
    "I couldn't produce a fully reliable answer to that question. Could you "
    "rephrase it or ask something more specific?"
)


class GuardrailedRAGState(TypedDict):
    query: str
    retrieved_docs: list[Document]
    context: str
    prompt: ChatPromptTemplate
    response: str
    guardrail_status: Literal["ok", "exception", "refrain"]
    guardrail_stage: Literal["input", "retrieval", "output"]
    guardrail_message: str


def retrieve(state: GuardrailedRAGState) -> dict:
    retrieved_docs = get_retriever().invoke(state["query"])
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return {"retrieved_docs": retrieved_docs, "context": context}


def augmentation(state: GuardrailedRAGState) -> dict:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt.prompt),
            ("human", "context: {context}\n\nquery: {query}"),
        ]
    )
    return {"prompt": prompt}


def generation(state: GuardrailedRAGState) -> dict:
    rag_chain = state["prompt"] | llm | StrOutputParser()
    response = rag_chain.invoke(
        {"context": state["context"], "query": state["query"]}
    )
    return {"response": response}


def input_guardrail_node(state: GuardrailedRAGState) -> dict:
    query = state["query"]
    try:
        outcome = asyncio.run(validate_input(query))
    except ContentFilterFinishReasonError:
        logger.error("[input_guardrail] model content filter rejected a check")
        return {
            "guardrail_status": "exception",
            "guardrail_stage": "input",
            "guardrail_message": (
                "The input safety check was blocked by the model provider."
            ),
        }
    except ValidationError as error:
        logger.error("[input_guardrail] exception: %s", error)
        return {
            "guardrail_status": "exception",
            "guardrail_stage": "input",
            "guardrail_message": str(error),
        }
    if not outcome.validation_passed:
        logger.warning("[input_guardrail] refrain: %s", outcome.error)
        return {
            "guardrail_status": "refrain",
            "guardrail_stage": "input",
            "guardrail_message": outcome.error or "Input failed validation.",
        }
    return {
        "query": outcome.validated_output or query,
        "guardrail_status": "ok",
        "guardrail_stage": "input",
        "guardrail_message": "",
    }


def retrieval_guardrail_node(state: GuardrailedRAGState) -> dict:
    context = state["context"]
    if not context.strip():
        logger.warning("[retrieval_guardrail] refrain: no documents retrieved")
        return {
            "guardrail_status": "refrain",
            "guardrail_stage": "retrieval",
            "guardrail_message": "No relevant documents were retrieved.",
        }
    try:
        outcome = asyncio.run(validate_retrieval(context))
    except ValidationError as error:
        logger.error("[retrieval_guardrail] exception: %s", error)
        return {
            "guardrail_status": "exception",
            "guardrail_stage": "retrieval",
            "guardrail_message": str(error),
        }
    if not outcome.validation_passed:
        logger.warning("[retrieval_guardrail] refrain: %s", outcome.error)
        return {
            "guardrail_status": "refrain",
            "guardrail_stage": "retrieval",
            "guardrail_message": outcome.error or "Retrieved context failed validation.",
        }
    return {
        "guardrail_status": "ok",
        "guardrail_stage": "retrieval",
        "guardrail_message": "",
    }


def output_guardrail_node(state: GuardrailedRAGState) -> dict:
    try:
        outcome = asyncio.run(
            validate_output(state["response"], query=state["query"])
        )
    except ValidationError as error:
        logger.error("[output_guardrail] exception: %s", error)
        return {
            "guardrail_status": "exception",
            "guardrail_stage": "output",
            "guardrail_message": str(error),
        }
    if not outcome.validation_passed:
        logger.warning("[output_guardrail] refrain: %s", outcome.error)
        return {
            "guardrail_status": "refrain",
            "guardrail_stage": "output",
            "guardrail_message": outcome.error or "Response failed validation.",
        }
    return {
        "guardrail_status": "ok",
        "guardrail_stage": "output",
        "guardrail_message": "",
    }


def guardrail_router(state: GuardrailedRAGState) -> str:
    return state["guardrail_status"]


def error_fallback_node(state: GuardrailedRAGState) -> dict:
    logger.error(
        "[error_fallback] stage=%s message=%s",
        state.get("guardrail_stage"),
        state.get("guardrail_message"),
    )
    return {
        "response": CRITICAL_FALLBACK_MESSAGE,
        "retrieved_docs": state.get("retrieved_docs", []),
    }


def soft_fallback_node(state: GuardrailedRAGState) -> dict:
    logger.warning(
        "[soft_fallback] stage=%s message=%s",
        state.get("guardrail_stage"),
        state.get("guardrail_message"),
    )
    return {
        "response": SOFT_FALLBACK_MESSAGE,
        "retrieved_docs": state.get("retrieved_docs", []),
    }


graph_builder = StateGraph(GuardrailedRAGState)
graph_builder.add_node("input_guardrail", input_guardrail_node)
graph_builder.add_node("retrieve", retrieve)
graph_builder.add_node("retrieval_guardrail", retrieval_guardrail_node)
graph_builder.add_node("augmentation", augmentation)
graph_builder.add_node("generation", generation)
graph_builder.add_node("output_guardrail", output_guardrail_node)
graph_builder.add_node("error_fallback", error_fallback_node)
graph_builder.add_node("soft_fallback", soft_fallback_node)
graph_builder.add_edge(START, "input_guardrail")
graph_builder.add_conditional_edges(
    "input_guardrail",
    guardrail_router,
    {"ok": "retrieve", "exception": "error_fallback", "refrain": "soft_fallback"},
)
graph_builder.add_edge("retrieve", "retrieval_guardrail")
graph_builder.add_conditional_edges(
    "retrieval_guardrail",
    guardrail_router,
    {"ok": "augmentation", "exception": "error_fallback", "refrain": "soft_fallback"},
)
graph_builder.add_edge("augmentation", "generation")
graph_builder.add_edge("generation", "output_guardrail")
graph_builder.add_conditional_edges(
    "output_guardrail",
    guardrail_router,
    {"ok": END, "exception": "error_fallback", "refrain": "soft_fallback"},
)
graph_builder.add_edge("error_fallback", END)
graph_builder.add_edge("soft_fallback", END)

graph = graph_builder.compile()
