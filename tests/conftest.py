"""
Shared fixtures for all tests.

pytest discovers this file by name and makes its fixtures
available to every test file automatically.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_course_assistant.dependencies import (
    get_document_repository,
    get_embedding_client,
    get_llm_client,
)
from ai_course_assistant.main import app


# ---------------------------------------------------------------------------
# Fakes — simple implementations that satisfy the same Protocol (interface)
# as the real clients, but return fixed data without calling any API.
# ---------------------------------------------------------------------------


class FakeLLM:
    def __init__(self, answer="fake answer"):
        self.answer = answer
        self.last_prompt = None
        self.last_system = None

    async def generate(self, prompt, *, system=None):
        self.last_prompt = prompt
        self.last_system = system
        return self.answer

    async def stream(self, prompt, *, system=None):
        self.last_prompt = prompt
        self.last_system = system
        for word in self.answer.split():
            yield word + " "


class FakeLLMEmpty:
    """Simulates an empty LLM response (triggers StopAsyncIteration)."""

    async def generate(self, prompt, *, system=None):
        return ""

    async def stream(self, prompt, *, system=None):
        return
        yield  # required for Python to recognize this as an async generator


class FakeLLMError:
    """Raises an error during generate or mid-stream."""

    def __init__(self, error):
        self.error = error

    async def generate(self, prompt, *, system=None):
        raise self.error

    async def stream(self, prompt, *, system=None):
        yield "partial "
        raise self.error


class FakeEmbeddingClient:
    def __init__(self, embeddings=None):
        self.embeddings = embeddings or [[0.1, 0.2, 0.3]]
        self.last_texts = None

    async def embed(self, texts):
        self.last_texts = texts
        return self.embeddings


class FakeDocumentRepository:
    def __init__(self, search_results=None):
        self.stored = []
        self.search_results = search_results or []

    async def insert(self, content, embedding):
        self.stored.append({"content": content, "embedding": embedding})

    async def search(self, embedding, limit=3):
        return self.search_results[:limit]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def fake_embedding_client():
    return FakeEmbeddingClient()


@pytest.fixture
def fake_repository():
    return FakeDocumentRepository(
        search_results=[
            {"content": "Python class is on Monday", "distance": 0.1},
            {"content": "Java class is on Tuesday", "distance": 0.3},
        ]
    )


@pytest.fixture
def client(fake_llm, fake_embedding_client, fake_repository):
    """TestClient with all real dependencies replaced by fakes."""

    @asynccontextmanager
    async def test_lifespan(app: FastAPI):
        app.state.pool = None
        yield

    app.router.lifespan_context = test_lifespan

    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    app.dependency_overrides[get_embedding_client] = lambda: fake_embedding_client
    app.dependency_overrides[get_document_repository] = lambda: fake_repository

    yield TestClient(app)

    app.dependency_overrides.clear()
