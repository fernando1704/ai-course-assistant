from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="AI Course Assistant")


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]


@app.get("/health")
def health() -> HealthResponse:
    return HealthResponse(status="ok")
