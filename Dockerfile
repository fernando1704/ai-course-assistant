FROM python:3.13-slim

RUN pip install uv

COPY pyproject.toml uv.lock README.md ./

COPY ./src ./src

RUN uv sync --no-dev

EXPOSE 8000

CMD ["uv", "run", "fastapi", "run", "src/ai_course_assistant/main.py", "--host", "0.0.0.0", "--port", "8000"]