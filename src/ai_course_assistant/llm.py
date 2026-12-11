import json
from collections.abc import AsyncIterator, Generator
from contextlib import contextmanager
from typing import Any, Protocol

import httpx

from ai_course_assistant.errors import LLMError, LLMTimeoutError, LLMUnavailableError


def _build_messages(prompt: str, *, system: str | None = None) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if system:
        messages.append(
            {
                "role": "system",
                "content": system,
            }
        )

    messages.append({"role": "user", "content": prompt})

    return messages


def _build_payload(
    model: str, prompt: str, *, system: str | None = None, stream: bool = False
) -> dict[str, Any]:
    return {
        "model": model,
        "messages": _build_messages(prompt=prompt, system=system),
        "stream": stream,
        "options": {"temperature": 0.3},
    }


@contextmanager
def _translate_errors(base_url: str, timeout: float) -> Generator[None]:
    try:
        yield
    except httpx.TimeoutException as e:
        raise LLMTimeoutError(f"Timeout: LLM did not respond within {timeout}s") from e
    except httpx.ConnectError as e:
        raise LLMUnavailableError(f"Could not connect to Ollama at {base_url}") from e
    except httpx.HTTPError as e:
        raise LLMError(f"Ollama request failed: {e}") from e


class LLMClient(Protocol):
    async def generate(self, prompt: str, *, system: str | None = None) -> str: ...

    def stream(
        self, prompt: str, *, system: str | None = None
    ) -> AsyncIterator[str]: ...


class OllamaClient:
    def __init__(self, base_url: str, model: str, timeout: float) -> None:
        self.base_url = base_url
        self.model = model
        self.timeout = timeout

    async def generate(self, prompt: str, *, system: str | None = None) -> str:

        with _translate_errors(base_url=self.base_url, timeout=self.timeout):
            async with httpx.AsyncClient(
                base_url=self.base_url, timeout=self.timeout
            ) as client:
                response = await client.post(
                    "/api/chat",
                    json=_build_payload(model=self.model, prompt=prompt, system=system),
                )
                response.raise_for_status()
                data = response.json()

            return str(data["message"]["content"])

    async def stream(
        self, prompt: str, *, system: str | None = None
    ) -> AsyncIterator[str]:

        with _translate_errors(base_url=self.base_url, timeout=self.timeout):
            async with (
                httpx.AsyncClient(
                    base_url=self.base_url, timeout=self.timeout
                ) as client,
                client.stream(
                    "POST",
                    "/api/chat",
                    json=_build_payload(
                        model=self.model, prompt=prompt, system=system, stream=True
                    ),
                ) as response,
            ):
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue

                    data = json.loads(line)

                    chunk = data["message"]["content"]

                    if chunk:
                        yield chunk
                    if data["done"]:
                        break
