import pytest
from pydantic import ValidationError

from ai_course_assistant.schemas import AskRequest, DocumentRequest, SearchRequest


def test_ask_request_valid():
    req = AskRequest(question="What is RAG?")
    assert req.question == "What is RAG?"
    assert req.top_k == 3


def test_ask_request_custom_top_k():
    req = AskRequest(question="What is RAG?", top_k=5)
    assert req.top_k == 5


def test_ask_request_strips_whitespace():
    req = AskRequest(question="  What is RAG?  ")
    assert req.question == "What is RAG?"


def test_ask_request_too_short():
    with pytest.raises(ValidationError):
        AskRequest(question="ab")


def test_ask_request_top_k_out_of_range():
    with pytest.raises(ValidationError):
        AskRequest(question="valid question", top_k=0)

    with pytest.raises(ValidationError):
        AskRequest(question="valid question", top_k=11)


def test_document_request_valid():
    req = DocumentRequest(content="This is a valid document content")
    assert req.content == "This is a valid document content"


def test_document_request_too_short():
    with pytest.raises(ValidationError):
        DocumentRequest(content="short")


def test_search_request_valid():
    req = SearchRequest(query="python classes")
    assert req.query == "python classes"
    assert req.limit == 3


def test_search_request_custom_limit():
    req = SearchRequest(query="python classes", limit=5)
    assert req.limit == 5
