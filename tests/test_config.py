from ai_course_assistant.config import Settings


def test_settings_reads_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_CHAT_MODEL", "test-model")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:8080")
    monkeypatch.setenv("OLLAMA_TIMEOUT", "50")

    settings = Settings()

    assert settings.ollama_chat_model == "test-model"
    assert settings.ollama_base_url == "http://127.0.0.1:8080"
    assert settings.ollama_timeout == 50.0
