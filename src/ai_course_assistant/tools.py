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
    },
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "List all documents in the database",
            "parameters": {},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "count_documents",
            "description": "Count documents in the database",
            "parameters": {},
        },
    },
]


async def execute_tool(name: str, arguments: dict, embedding_client, repository) -> str:
    if name == "search_documents":
        query = arguments["query"]
        limit = arguments.get("limit", 3)

        embeddings = await embedding_client.embed([query])
        documents = await repository.search(embedding=str(embeddings[0]), limit=limit)

        return "\n".join(d["content"] for d in documents)
    if name == "list_documents":
        documents = await repository.list_all()
        lines = [f"{i + 1}. {d['content']}" for i, d in enumerate(documents)]
        return "Documents found:\n" + "\n".join(lines)
    if name == "count_documents":
        total_docs = await repository.count()
        return str(total_docs)

    return f"Unknown tool: {name}"
