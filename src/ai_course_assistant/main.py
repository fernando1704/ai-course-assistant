import logging
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ai_course_assistant.dependencies import get_llm_client
from ai_course_assistant.errors import LLMError, LLMTimeoutError, LLMUnavailableError
from ai_course_assistant.llm import LLMClient
from ai_course_assistant.schemas import AskRequest, AskResponse, HealthResponse

app = FastAPI(title="AI Course Assistant")

SYSTEM_PROMPT = (
    "You are a helpful assistant for questions about courses. Answer concisely."
)

logger = logging.getLogger(__name__)


@app.get("/health")
def health() -> HealthResponse:
    return HealthResponse(status="ok")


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
    return StreamingResponse(chunks, media_type="text/plain")


@app.exception_handler(LLMTimeoutError)
async def llm_timeout_handler(request: Request, exc: LLMTimeoutError) -> JSONResponse:
    logger.warning("LLM timeout: %s", exc)
    return JSONResponse(
        status_code=504,
        content={"detail": "The language model took too long to respond."},
    )


@app.exception_handler(LLMUnavailableError)
async def llm_unavailable_handler(
    request: Request, exc: LLMUnavailableError
) -> JSONResponse:
    logger.warning("LLM unavailable: %s", exc)
    return JSONResponse(
        status_code=503, content={"detail": "Could not connect to the language model."}
    )


@app.exception_handler(LLMError)
async def llm_error_handler(request: Request, exc: LLMError) -> JSONResponse:
    logger.warning("LLM error: %s", exc)
    return JSONResponse(
        status_code=502, content={"detail": "The language model returned an error."}
    )
