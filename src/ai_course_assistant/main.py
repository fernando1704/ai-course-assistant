import logging
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI
from fastapi.responses import StreamingResponse

from ai_course_assistant.config import Settings, get_settings
from ai_course_assistant.dependencies import get_llm_client
from ai_course_assistant.errors import LLMError
from ai_course_assistant.handlers import register_exception_handlers
from ai_course_assistant.llm import LLMClient
from ai_course_assistant.schemas import AskRequest, AskResponse, HealthResponse

logger = logging.getLogger(__name__)

app = FastAPI(title="AI Course Assistant")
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
