# AI Course Assistant

A RAG (Retrieval-Augmented Generation) assistant that answers questions about courses. Instead of relying solely on the LLM's training data, it searches a vector database for relevant course documents and uses them as context to generate grounded answers.

## How it works

1. Course documents are stored as vector embeddings in PostgreSQL (pgvector)
2. When a question arrives, the system generates an embedding for it and finds the most similar documents
3. The retrieved documents are sent as context to a local LLM, which answers based only on them

## Stack

- **Python 3.13** with FastAPI
- **Ollama** (local LLM) — llama3.2 for chat, nomic-embed-text for embeddings
- **PostgreSQL + pgvector** for vector similarity search
- **Docker** for database infrastructure
- **httpx** for async HTTP calls
- **asyncpg** for async database access
- **pydantic-settings** for configuration

## Getting started

### Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) (package manager)
- [Ollama](https://ollama.com/) with models pulled:
  ```bash
  ollama pull llama3.2
  ollama pull nomic-embed-text
  ```
- Docker and Docker Compose

### Setup

```bash
# Clone the repository
git clone https://github.com/fernando1704/ai-course-assistant.git
cd ai-course-assistant

# Install dependencies
uv sync

# Start the database
docker compose up -d

# Initialize the database schema
uv run python scripts/init_db.py

# (Optional) Seed sample documents
uv run python scripts/seed_documents.py

# Copy and configure environment variables
cp .env.example .env

# Start the development server
fastapi dev src/ai_course_assistant/main.py
```

## Status

Under active development. Next steps: automated tests, agents/tool calling, observability and Docker deployment.
