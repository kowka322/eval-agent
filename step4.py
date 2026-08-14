from langchain_core.messages import HumanMessage, ToolMessage
from langchain_ollama import ChatOllama
from tools import ALL_TOOLS

llm = ChatOllama(model="qwen3:8b", reasoning=False)
llm_with_tools = llm.bind_tools(ALL_TOOLS)
tools_by_name = {t.name: t for t in ALL_TOOLS}

messages = [HumanMessage("what evaluation runs do I have?")]

response = llm_with_tools.invoke(messages)
messages.append(response)
print("model asked:", [c["name"] for c in response.tool_calls])

for call in response.tool_calls:
    result = tools_by_name[call["name"]].invoke(call["args"])
    print("result:", result[:200])
    messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

final = llm_with_tools.invoke(messages)
print("\nanswer:", final.content)