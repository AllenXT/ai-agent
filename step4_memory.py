import uuid

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from step3_graph import graph  # reuse the uncompiled StateGraph from step 3

# Checkpointer: saves the state after every node, keyed by thread_id.
# InMemorySaver is lost on exit; swap for SqliteSaver / PostgresSaver to persist.
app = graph.compile(checkpointer=InMemorySaver())


def new_config():
    return {"configurable": {"thread_id": str(uuid.uuid4())[:8]}}


config = new_config()
print("Commands: /new (new thread)  /state (inspect)  /quit")
print("thread:", config["configurable"]["thread_id"])

while True:
    user = input("\nyou> ").strip()
    if not user:
        continue
    if user == "/quit":
        break
    if user == "/new":
        config = new_config()
        print("thread:", config["configurable"]["thread_id"])
        continue
    if user == "/state":
        # Explore: the saved state for this thread
        snapshot = app.get_state(config)
        for m in snapshot.values.get("messages", []):
            print(f"  {type(m).__name__:12}", (m.text or str(getattr(m, "tool_calls", "")))[:70])
        continue

    # Only the NEW message is sent; the checkpointer loads earlier ones for this thread_id.
    # stream_mode="messages": yields (token_chunk, metadata) as the model generates
    print("bot>", end=" ")
    for chunk, meta in app.stream({"messages": [("user", user)]}, config, stream_mode="messages"):
        if isinstance(chunk, AIMessage) and meta["langgraph_node"] == "agent":
            if chunk.text:
                print(chunk.text, end="", flush=True)
            for tc in getattr(chunk, "tool_call_chunks", None) or chunk.tool_calls:
                if tc.get("name"):
                    print(f"\n  [tool: {tc['name']}]", end="")
    print()
