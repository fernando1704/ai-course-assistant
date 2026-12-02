import asyncio

from ai_course_assistant.config import get_settings
from ai_course_assistant.llm import LLMClient, OllamaClient


async def main() -> None:
    settings = get_settings()
    client: LLMClient = OllamaClient(
        settings.ollama_base_url, settings.ollama_chat_model, settings.ollama_timeout
    )

    response = await client.generate(
        prompt=(
            "Context: RAG stands for Retrieval-Augmented Generation. It is a technique "
            "where relevant documents are retrieved from a knowledge base and added to "
            "the prompt, so the language model answers based on them.\n\n"
            "Question: What is RAG?"
        ),
        system=(
            "Answer using ONLY the context provided. "
            "If the answer is not in the context, say you don't know."
        ),
    )
    print(response)


if __name__ == "__main__":
    asyncio.run(main())
