import asyncio

from httpx import AsyncClient


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    return dot / (norm_a * norm_b)


async def main() -> None:

    texts = [
        "Python course starts at 9am",
        "What time does the Python class begin?",
        "Chocolate cake recipe with eggs",
    ]

    async with AsyncClient(base_url="http://localhost:11434") as client:
        response = await client.post(
            "/api/embed",
            json={"model": "nomic-embed-text", "input": texts},
        )

        data = response.json()
        embeddings = data["embeddings"]

        print(
            f"Similaridade entre texto 0 vs texto 1 {
                cosine_similarity(embeddings[0], embeddings[1])
            }"
        )

        print(
            f"Similaridade entre texto 0 vs texto 2 {
                cosine_similarity(embeddings[0], embeddings[2])
            }"
        )

        print(
            f"Similaridade entre texto 1 vs texto 2 {
                cosine_similarity(embeddings[1], embeddings[2])
            }"
        )


if __name__ == "__main__":
    asyncio.run(main())
