from ai_course_assistant.config import Settings


def test_settings_default_values():
    settings = Settings()

    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.ollama_chat_model == "llama3.2"
    assert settings.ollama_timeout == 60.0
    assert settings.ollama_temperature == 0.3
    assert settings.ollama_embed_model == "nomic-embed-text"
    assert "assistant" in settings.database_url


def test_settings_reads_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_CHAT_MODEL", "test-model")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:8080")
    monkeypatch.setenv("OLLAMA_TIMEOUT", "50")
    monkeypatch.setenv("OLLAMA_TEMPERATURE", "0.5")
    monkeypatch.setenv("OLLAMA_EMBED_MODEL", "test-embed")
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost/testdb")

    settings = Settings()

    assert settings.ollama_chat_model == "test-model"
    assert settings.ollama_base_url == "http://127.0.0.1:8080"
    assert settings.ollama_timeout == 50.0
    assert settings.ollama_temperature == 0.5
    assert settings.ollama_embed_model == "test-embed"
    assert settings.database_url == "postgresql://test:test@localhost/testdb"
