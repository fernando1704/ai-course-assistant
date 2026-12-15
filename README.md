# AI Course Assistant

An AI-powered assistant that answers questions about courses using RAG (Retrieval-Augmented Generation) and an agent with tool calling. It runs entirely on local infrastructure with Ollama, using a vector database for semantic search and Prometheus for observability.

## How it works

1. Course documents are stored as vector embeddings in PostgreSQL (pgvector)
2. **RAG mode:** generates an embedding for the question, finds the most similar documents, and sends them as context to the LLM
3. **Agent mode:** the LLM autonomously decides which tools to call (search, list, count documents) in a loop until it can answer the question
4. All requests are logged and tracked with Prometheus metrics

## Stack

- **Python 3.13** with FastAPI
- **Ollama** (local LLM) — llama3.2 for chat, nomic-embed-text for embeddings
- **PostgreSQL + pgvector** for vector similarity search
- **Docker / Docker Compose** for containerization
- **Prometheus** metrics via prometheus-client
- **pytest** for automated testing
- **GitHub Actions** for CI (lint + tests)
- **httpx** for async HTTP calls
- **asyncpg** for async database access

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

Core features complete: RAG pipeline, agent with tool calling, observability (logging + Prometheus), Docker deployment, and CI pipeline with GitHub Actions.
