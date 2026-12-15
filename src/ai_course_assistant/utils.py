def build_rag_prompt(documents: list[dict], question: str) -> tuple[str, str]:

    documents_text = "\n".join(f"- {d['content']}" for d in documents)

    system = (
        "You are a helpful assistant. Answer the question based ONLY on the context "
        "provided. If the context doesn't contain the answer, say you don't know."
    )

    prompt = f"Context:\n{documents_text}\n\nQuestion: {question}"

    return system, prompt
