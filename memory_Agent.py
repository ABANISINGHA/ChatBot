from typing import TypedDict, List, Union
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
import os

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")  # Replace with your actual key
# Gemini LLM setup
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY  # Replace with your actual key
)

class AgentState(TypedDict):
    message: List[Union[HumanMessage, AIMessage]]
    
def process(state: AgentState) -> AgentState:
    """This node will solve the request"""
    response = llm.invoke(state["message"])
    state["message"].append(AIMessage(content = response.content))
    print("Response:", response.content)
    return state

graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)  
agent = graph.compile()

conversation_history = []

user_input = input("Enter your message: ")
while user_input.lower() != "exit":
    conversation_history.append(HumanMessage(content=user_input))
    result = agent.invoke({"message": conversation_history})
    print("AI Response:", result["message"]) #[-1].content)
    conversation_history = result["message"]  # Update history with the latest messages
    user_input = input("Enter your message (or type 'exit' to quit): ")
    # if user_input.lower() != "exit":
    #     conversation_history.append(HumanMessage(content=user_input))
