from langchain_core.messages import HumanMessage, ToolMessage

from agent.common import get_model
from agent.tools import ALL_TOOLS, calculate

# Explore: what the model actually sees for each tool
print("name:", calculate.name)
print("description:", calculate.description)
print("args:", calculate.args)
print("direct call:", calculate.invoke({"expression": "2 ** 10"}))

# bind_tools returns a new model that sends the tool schemas with every request
model = get_model().bind_tools(ALL_TOOLS)
tools_by_name = {t.name: t for t in ALL_TOOLS}

messages = [HumanMessage("What time is it in New York, and what is 1234 * 5678?")]

# Round 1: the model asks for tools instead of answering
ai_msg = model.invoke(messages)
messages.append(ai_msg)
print("\nstop_reason:", ai_msg.response_metadata.get("stop_reason"))
print("tool_calls:", ai_msg.tool_calls)  # list of {name, args, id}

# Run each requested tool ourselves; reply with a ToolMessage matched by tool_call_id
for call in ai_msg.tool_calls:
    result = tools_by_name[call["name"]].invoke(call["args"])
    print(f"ran {call['name']}({call['args']}) -> {result}")
    messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

# Round 2: send the whole history back; now the model can answer
final = model.invoke(messages)
print("\nstop_reason:", final.response_metadata.get("stop_reason"))
print("answer:", final.text)

# Explore: the full message history
for m in messages + [final]:
    print(f"  {type(m).__name__:12}", (m.text or str(getattr(m, 'tool_calls', '')))[:70])
