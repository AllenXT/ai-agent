from langchain_core.messages import HumanMessage, SystemMessage

from agent.common import get_model

model = get_model()

# 1. invoke with a plain string -> wrapped as a HumanMessage
reply = model.invoke("Explain what an AI agent is in one sentence.")
print("[1]", reply.text)

# 2. invoke with a message list
messages = [
    SystemMessage("You are a patient programming teacher. Keep answers short."),
    HumanMessage("What's the difference between LangChain and LangGraph?"),
]
reply = model.invoke(messages)
print("\n[2]", reply.text)

# Explore the returned AIMessage
print("\ntype:", type(reply).__name__)
print("usage:", reply.usage_metadata)
print("block types:", [b["type"] for b in reply.content] if isinstance(reply.content, list) else "str")

# 3. stream -> yields AIMessageChunk pieces as they are generated
print("\n[3]", end=" ")
for chunk in model.stream("Count from 1 to 10, comma-separated."):
    print(chunk.text, end="", flush=True)
print()
