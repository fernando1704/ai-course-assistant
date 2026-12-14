from ai_course_assistant.utils import build_rag_prompt


def test_build_rag_prompt_returns_system_and_prompt():
    documents = [
        {"content": "Python class on Monday"},
        {"content": "Java class on Tuesday"},
    ]

    system, prompt = build_rag_prompt(documents=documents, question="When is Python?")

    assert "based ONLY on the context" in system
    assert "Python class on Monday" in prompt
    assert "Java class on Tuesday" in prompt
    assert "When is Python?" in prompt


def test_build_rag_prompt_formats_documents_as_list():
    documents = [{"content": "doc one"}, {"content": "doc two"}]

    _, prompt = build_rag_prompt(documents=documents, question="test")

    assert "- doc one" in prompt
    assert "- doc two" in prompt


def test_build_rag_prompt_with_empty_documents():
    system, prompt = build_rag_prompt(documents=[], question="anything")

    assert "Context:" in prompt
    assert "anything" in prompt
    assert "based ONLY" in system
