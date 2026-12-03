import pytest
from fastapi.testclient import TestClient

from ai_course_assistant.dependencies import get_llm_client
from ai_course_assistant.main import app


@pytest.fixture
def fake_llm():
    return FakeLLM("fake answer")


@pytest.fixture
def client(fake_llm):
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    yield TestClient(app)
    app.dependency_overrides.clear()


class FakeLLM:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.last_prompt: str | None = None

    async def generate(self, prompt: str, *, system: str | None = None) -> str:
        self.last_prompt = prompt
        return self.answer


def test_ask_returns_llm_answer(client, fake_llm):
    response = client.post("/ask", json={"question": "What is RAG?"})

    assert response.status_code == 200
    assert response.json() == {"answer": fake_llm.answer}
