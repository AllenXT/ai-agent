from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from agent.common import get_model
from agent.tools import ALL_TOOLS

SYSTEM = SystemMessage("You are a helpful study assistant. Use tools when they help.")

model = get_model().bind_tools(ALL_TOOLS)


# State: MessagesState = {"messages": list}, with an "append" reducer,
# so a node returning {"messages": [msg]} adds to the list instead of replacing it.
# Explore: print(MessagesState.__annotations__)


# Node: a function (state) -> partial state update
def call_model(state: MessagesState):
    response = model.invoke([SYSTEM] + state["messages"])
    return {"messages": [response]}


# Router: picks the next node from the current state
# (same idea as langgraph.prebuilt.tools_condition)
def should_continue(state: MessagesState):
    last = state["messages"][-1]
    return "tools" if last.tool_calls else END


graph = StateGraph(MessagesState)
graph.add_node("agent", call_model)
graph.add_node("tools", ToolNode(ALL_TOOLS))  # runs every tool_call, returns ToolMessages
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", should_continue, ["tools", END])
graph.add_edge("tools", "agent")  # the loop
app = graph.compile()

if __name__ == "__main__":
    # Explore: paste into https://mermaid.live to see the graph
    print(app.get_graph().draw_mermaid())

    question = "What year is it now in Tokyo? Then calculate how many years have passed since 2015."

    # stream_mode="updates": yields {node_name: update} after each node runs
    for step in app.stream({"messages": [("user", question)]}, stream_mode="updates"):
        for node, update in step.items():
            for msg in update["messages"]:
                print(f"\n--- {node} -> {type(msg).__name__}")
                print(msg.tool_calls if getattr(msg, "tool_calls", None) else msg.text)

    # Or get only the final state:
    # result = app.invoke({"messages": [("user", question)]})
    # print(result["messages"][-1].text)
