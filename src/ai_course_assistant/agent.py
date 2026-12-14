from ai_course_assistant.llm import LLMClient, _build_messages
from ai_course_assistant.tools import TOOLS, execute_tool

MAX_AGENT_ITERATIONS = 5


async def run_agent(
    question: str, llm_client: LLMClient, embedding_client, repository
) -> str:

    system = (
        "You are a helpful assistant. Answer the question based on the context provided. "
        "If the context doesn't contain the answer, you can demand tools to improve the search."
    )

    messages = _build_messages(prompt=question, system=system)

    iteration_count = 1

    response = await llm_client.chat(messages=messages, tools=TOOLS)

    while iteration_count < MAX_AGENT_ITERATIONS and response["message"].get(
        "tool_calls"
    ):
        tool_call = response["message"]["tool_calls"][0]
        tool_result = await execute_tool(
            name=tool_call["function"]["name"],
            arguments=tool_call["function"]["arguments"],
            embedding_client=embedding_client,
            repository=repository,
        )
        messages.append(response["message"])
        messages.append(
            {
                "role": "tool",
                "content": tool_result,
            }
        )

        iteration_count += 1

        response = await llm_client.chat(messages=messages, tools=TOOLS)

    return response["message"]["content"]
