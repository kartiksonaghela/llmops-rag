from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from langchain_core.output_parsers import StrOutputParser
from pathlib import Path
from dotenv import load_dotenv
from langfuse import get_client
from langfuse.langchain import CallbackHandler
from src.aicredits_config import configure_aicredits
from src.config.parameter_config import params_config


# load the API key and route OpenAI-compatible clients through AICredits
REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")
configure_aicredits()
rag_params = params_config["rag_app"]
PROCESSED_TRANSCRIPTS_DIR = REPO_ROOT / "data" / "processed"
VECTOR_STORE_DIR = REPO_ROOT / "saved-embeddings"

# Fetch the selected, versioned system prompt from Langfuse.
langfuse = get_client()
langfuse_prompt = langfuse.get_prompt(
    name=rag_params["prompt_name"],
    type="text",
    label=rag_params["prompt_label"],
)
langfuse_handler = CallbackHandler()

# Create the chat and embedding clients.
llm = ChatOpenAI(model=rag_params["llm"])
embedder = OpenAIEmbeddings(
    model=rag_params["embedding_model"],
    dimensions=rag_params["embedding_dimensions"],
)

chunk_size = rag_params["chunk_size"]
chunk_overlap = rag_params["chunk_overlap"]


def upsert_documents(chunk_size: int, chunk_overlap: int):
    loader = DirectoryLoader(
        path=PROCESSED_TRANSCRIPTS_DIR.as_posix(),
        loader_cls=TextLoader,
        show_progress=True,
    )
    docs = loader.load()

    chunker = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=rag_params["tokenizer_encoding"],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = chunker.split_documents(docs)

    vector_store = Chroma(
        collection_name=rag_params["collection_name"],
        embedding_function=embedder,
        persist_directory=VECTOR_STORE_DIR.as_posix(),
    )
    vector_store.add_documents(chunks)
    return vector_store


def load_knowledge_base():
    return Chroma(
        collection_name=rag_params["collection_name"],
        embedding_function=embedder,
        persist_directory=VECTOR_STORE_DIR.as_posix(),
    )


if VECTOR_STORE_DIR.exists():
    vs = load_knowledge_base()
else:
    vs = upsert_documents(chunk_size, chunk_overlap)


# create the retriever
retriever = vs.as_retriever(search_type="similarity",
                            search_kwargs={"k": rag_params["k"]})



class RAGState(TypedDict):
    
    query: str 
    retrieved_docs: list[Document]
    context: str 
    prompt: ChatPromptTemplate
    response: str


def retrieve(state: RAGState) -> dict:
    query = state["query"]
    retrieved_docs = retriever.invoke(query)
    
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    return {"retrieved_docs":retrieved_docs,
            "context":context}



def augmentation(state: RAGState) -> dict:

    prompt = ChatPromptTemplate.from_messages([
        ("system", langfuse_prompt.get_langchain_prompt()),
        ("human", "context: {context}\n\nquery: {query}")
    ])
    prompt.metadata = {"langfuse_prompt": langfuse_prompt}
    
    return {"prompt": prompt}



def generation(state: RAGState) -> dict:
    
    query = state["query"]
    context = state["context"]
    prompt = state["prompt"]
    
    rag_chain = prompt | llm | StrOutputParser()
    response = rag_chain.invoke(
        {"context": context, "query": query},
        config={"callbacks": [langfuse_handler]},
    )
    
    return {"response":response}



# create the graph
graph_builder = StateGraph(RAGState)

graph_builder.add_node("retrieve", retrieve)
graph_builder.add_node("augmentation", augmentation)
graph_builder.add_node("generation", generation)

graph_builder.add_edge(START,"retrieve")
graph_builder.add_edge("retrieve","augmentation")
graph_builder.add_edge("augmentation","generation")
graph_builder.add_edge("generation",END)

graph = graph_builder.compile()



