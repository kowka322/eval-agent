from langchain_ollama import ChatOllama
from tools import ALL_TOOLS

llm = ChatOllama(model="qwen3:8b", reasoning=False)
llm_with_tools = llm.bind_tools(ALL_TOOLS)

response = llm_with_tools.invoke("Hi, how are you?")

print("CONTENT:", repr(response.content))
print("TOOL_CALLS:", response.tool_calls)