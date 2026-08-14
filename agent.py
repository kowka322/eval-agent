from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from tools import ALL_TOOLS

SYSTEM = (
    "You are an assistant that answers questions about evaluation runs of a "
    "prompt evaluation harness. Use the provided tools to look up real data. "
    "Never invent run ids, metrics, or test cases. If you do not know a run "
    "id, call list_runs first. Keep answers short and factual."
)

llm = ChatOllama(model="qwen3:8b", reasoning=False)
agent = create_agent(model=llm, tools=ALL_TOOLS, system_prompt=SYSTEM)

while True:
    question = input("\n> ")
    if question.strip() in {"exit", "quit", ""}:
        break
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    print(result["messages"][-1].content)