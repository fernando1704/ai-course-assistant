import logging
from contextlib import asynccontextmanager
from typing import Annotated

import asyncpg
import httpx
from fastapi import Depends, FastAPI
from fastapi.responses import Response, StreamingResponse
from prometheus_client import generate_latest

from ai_course_assistant.agent import run_agent
from ai_course_assistant.config import Settings, get_settings
from ai_course_assistant.dependencies import (
    get_document_repository,
    get_embedding_client,
    get_llm_client,
)
from ai_course_assistant.embeddings import EmbeddingClient
from ai_course_assistant.errors import LLMError
from ai_course_assistant.handlers import register_exception_handlers
from ai_course_assistant.llm import LLMClient
from ai_course_assistant.middleware import logging_middleware
from ai_course_assistant.repository import DocumentRepository
from ai_course_assistant.schemas import (
    AskRequest,
    AskResponse,
    DocumentRequest,
    DocumentResponse,
    HealthResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
)
from ai_course_assistant.utils import build_rag_prompt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    pool = await asyncpg.create_pool(settings.database_url)
    app.state.pool = pool
    yield

    await pool.close()


app = FastAPI(title="AI Course Assistant", lifespan=lifespan)
register_exception_handlers(app)
app.middleware("http")(logging_middleware)

SYSTEM_PROMPT = (
    "You are a helpful assistant for questions about courses. Answer concisely."
)


@app.get("/health")
async def health(
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    try:
        async with httpx.AsyncClient(base_url=settings.ollama_base_url) as client:
            response = await client.get("/api/tags")
            response.raise_for_status()

            return HealthResponse(status="ok")
    except httpx.HTTPError:
        return HealthResponse(status="degraded")


@app.post("/embed")
async def embed(
    body: DocumentRequest,
    client: Annotated[EmbeddingClient, Depends(get_embedding_client)],
    repository: Annotated[DocumentRepository, Depends(get_document_repository)],
) -> DocumentResponse:

    embedding = await client.embed(texts=[body.content])

    await repository.insert(content=body.content, embedding=str(embedding[0]))

    return DocumentResponse(message="Document stored successfully")


@app.post("/documents/search")
async def documents_search(
    body: SearchRequest,
    client: Annotated[EmbeddingClient, Depends(get_embedding_client)],
    repository: Annotated[DocumentRepository, Depends(get_document_repository)],
) -> SearchResponse:

    embedding = await client.embed(texts=[body.query])
    documents = await repository.search(embedding=str(embedding[0]), limit=body.limit)

    response = SearchResponse(
        results=[
            SearchResult(content=d["content"], distance=d["distance"])
            for d in documents
        ]
    )

    return response


@app.post("/ask/rag")
async def rag(
    body: AskRequest,
    llm_client: Annotated[LLMClient, Depends(get_llm_client)],
    client: Annotated[EmbeddingClient, Depends(get_embedding_client)],
    repository: Annotated[DocumentRepository, Depends(get_document_repository)],
) -> AskResponse:
    embedding = await client.embed([body.question])
    documents = await repository.search(embedding=str(embedding[0]), limit=body.top_k)

    system, prompt = build_rag_prompt(documents=documents, question=body.question)

    response = await llm_client.generate(prompt=prompt, system=system)

    return AskResponse(answer=response)


@app.post("/ask/rag/stream")
async def rag_stream(
    body: AskRequest,
    llm: Annotated[LLMClient, Depends(get_llm_client)],
    client: Annotated[EmbeddingClient, Depends(get_embedding_client)],
    repository: Annotated[DocumentRepository, Depends(get_document_repository)],
) -> StreamingResponse:
    embedding = await client.embed(texts=[body.question])
    documents = await repository.search(embedding=str(embedding[0]), limit=body.top_k)

    system, prompt = build_rag_prompt(documents=documents, question=body.question)

    chunks = llm.stream(prompt=prompt, system=system)

    try:
        first_chunk = await anext(chunks)
    except StopAsyncIteration:
        return StreamingResponse("[empty response]", media_type="text/plain")

    async def body():
        yield first_chunk
        try:
            async for chunk in chunks:
                yield chunk
        except LLMError as e:
            logger.warning("Error while reading chunks %s", e)
            yield "\n[response interrupted]"

    return StreamingResponse(content=body(), media_type="text/plain")


@app.post("/ask/agent")
async def ask_agent(
    body: AskRequest,
    llm_client: Annotated[LLMClient, Depends(get_llm_client)],
    embedding_client: Annotated[EmbeddingClient, Depends(get_embedding_client)],
    repository: Annotated[DocumentRepository, Depends(get_document_repository)],
) -> AskResponse:

    response = await run_agent(
        question=body.question,
        llm_client=llm_client,
        embedding_client=embedding_client,
        repository=repository,
    )

    return AskResponse(answer=response)


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type="text/plain")
