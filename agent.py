from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import ToolMessage
from langchain_ollama import ChatOllama
from tools import ALL_TOOLS

SYSTEM = (
    "You are an assistant that answers questions about evaluation runs of a "
    "prompt evaluation harness. Use the provided tools to look up real data. "
    "Never invent run ids, metrics, or test cases. If you do not know a run "
    "id, call list_runs first. Keep answers short and factual."
)


@wrap_tool_call
def handle_tool_errors(request, handler):
    """Return tool failures to the model instead of crashing the agent."""
    try:
        return handler(request)
    except Exception as e:
        return ToolMessage(
            content=f"Tool failed: {e}",
            tool_call_id=request.tool_call["id"],
        )


llm = ChatOllama(model="qwen3:8b", reasoning=False)
agent = create_agent(
    model=llm,
    tools=ALL_TOOLS,
    system_prompt=SYSTEM,
    middleware=[handle_tool_errors],
)

while True:
    question = input("\n> ")
    if question.strip() in {"exit", "quit", ""}:
        break
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    print(result["messages"][-1].content)