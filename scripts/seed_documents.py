import asyncio

import asyncpg
from httpx import AsyncClient


async def main() -> None:

    documents = [
        "The Python course runs every Monday and Wednesday from 9am to 11am.",
        "Prerequisites for the Python course include basic programming knowledge.",
        "The JavaScript course covers React, Node.js, and TypeScript.",
        "Students can enroll in up to 3 courses per semester.",
        "The final project is worth 40% of the total grade.",
        "Office hours are available on Fridays from 2pm to 4pm.",
    ]

    async with AsyncClient(base_url="http://localhost:11434") as client:
        response = await client.post(
            "/api/embed", json={"model": "nomic-embed-text", "input": documents}
        )
        data = response.json()
        embeddings = data["embeddings"]

        conn = await asyncpg.connect(
            "postgresql://assistant:assistant@localhost:5432/ai_course_assistant"
        )

        for i in range(len(documents)):
            await conn.execute(
                "INSERT INTO documents (content, embedding) VALUES ($1, $2)",
                documents[i],
                str(embeddings[i]),
            )

        print("Documents created")
        await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
