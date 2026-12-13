import logging
from contextlib import asynccontextmanager
from typing import Annotated

import asyncpg
import httpx
from fastapi import Depends, FastAPI
from fastapi.responses import StreamingResponse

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


@app.post("/ask")
async def ask(
    body: AskRequest, llm: Annotated[LLMClient, Depends(get_llm_client)]
) -> AskResponse:
    answer = await llm.generate(prompt=body.question, system=SYSTEM_PROMPT)
    return AskResponse(answer=answer)


@app.post("/ask/stream")
async def ask_stream(
    body: AskRequest, llm: Annotated[LLMClient, Depends(get_llm_client)]
) -> StreamingResponse:
    chunks = llm.stream(prompt=body.question, system=SYSTEM_PROMPT)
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

    return StreamingResponse(body(), media_type="text/plain")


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
