from typing import List, Dict, Any, TypedDict
from langgraph.graph import StateGraph

class AgentState(TypedDict):
    message: str
    

def geet_node(state: AgentState) -> AgentState:
    state['message'] = "Hey" + state["message"] + ",how is your day going?"

    return state

graph = StateGraph(AgentState)
graph.add_node("greet", geet_node)

graph.set_entry_point("greet")
graph.set_finish_point("greet")

app = graph.compile()

from IPython.display import display, Image
display(Image(app.get_graph().draw_mermaid_png()))
