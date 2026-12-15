import asyncpg


class DocumentRepository:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self.pool = pool

    async def insert(self, content: str, embedding: str) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO documents (content, embedding) VALUES ($1, $2)",
                content,
                embedding,
            )

    async def search(self, embedding: str, limit: int = 3) -> list[dict]:
        async with self.pool.acquire() as conn:
            result = await conn.fetch(
                """SELECT content, embedding <=> $1 AS distance
                                    FROM documents
                                    ORDER BY embedding <=> $1
                                    LIMIT $2
                                    """,
                embedding,
                limit,
            )

            return result

    async def list_all(self) -> list[dict]:
        async with self.pool.acquire() as conn:
            result = await conn.fetch("SELECT content FROM documents")

            return result

    async def count(self) -> int:
        async with self.pool.acquire() as conn:
            result = await conn.fetchval("SELECT COUNT(*) FROM documents")

            return result
