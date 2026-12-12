import asyncio

import asyncpg
from httpx import AsyncClient


async def main() -> None:
    question = "How many courses can I enroll?"
    async with AsyncClient(base_url="http://localhost:11434") as client:
        response = await client.post(
            "/api/embed", json={"model": "nomic-embed-text", "input": question}
        )

        data = response.json()

        conn = await asyncpg.connect(
            "postgresql://assistant:assistant@localhost:5432/ai_course_assistant"
        )

        result = await conn.fetch(
            """SELECT content, embedding <=> $1 AS distance
                    FROM documents
                    ORDER BY embedding <=> $1
                    LIMIT 3
                    """,
            str(data["embeddings"][0]),
        )

        for r in result:
            print(r["content"], " ", r["distance"])

        await conn.close()


asyncio.run(main())
