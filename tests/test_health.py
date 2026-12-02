from fastapi.testclient import TestClient

from ai_course_assistant.main import app

client = TestClient(app=app)


def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
