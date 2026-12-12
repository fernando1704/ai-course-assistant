from typing import Protocol

from httpx import AsyncClient


class EmbeddingClient(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class OllamaEmbeddingClient:
    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url
        self.model = model

    async def embed(self, texts: list[str]) -> list[list[float]]:
        async with AsyncClient(base_url=self.base_url) as client:
            response = await client.post(
                "/api/embed", json={"model": self.model, "input": texts}
            )
            response.raise_for_status()
            data = response.json()

            return data["embeddings"]
