TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search course documents by semantic similarity",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"},
                    "limit": {
                        "type": "integer",
                        "description": "Max number of results",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        },
    }
]


async def execute_tool(name: str, arguments: dict, embedding_client, repository) -> str:
    if name == "search_documents":
        query = arguments["query"]
        limit = arguments.get("limit", 3)

        embeddings = await embedding_client.embed([query])
        documents = await repository.search(embedding=str(embeddings[0]), limit=limit)

        return "\n".join(d["content"] for d in documents)

    return f"Unknown tool: {name}"
