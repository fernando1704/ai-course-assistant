from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.responses import StreamingResponse

from ai_course_assistant.dependencies import get_llm_client
from ai_course_assistant.handlers import register_exception_handlers
from ai_course_assistant.llm import LLMClient
from ai_course_assistant.schemas import AskRequest, AskResponse, HealthResponse

app = FastAPI(title="AI Course Assistant")
register_exception_handlers(app)
SYSTEM_PROMPT = (
    "You are a helpful assistant for questions about courses. Answer concisely."
)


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
