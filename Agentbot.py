from typing import TypedDict, List
from langchain_core.messages import BaseMessage, HumanMessage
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
    message: List[HumanMessage]

Openai_llm = ChatOpenAI(
    model="gpt-4o", 
    temperature=0.7,
    max_tokens=500,
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

def prcess(state: AgentState) -> AgentState:
    response = llm.invoke(state["message"])

    print("Response:", response.content)
    return state

graph = StateGraph(AgentState)
graph.add_node("process", prcess)
graph.add_edge(START, "process")
graph.add_edge("process", END)
agent = graph.compile()

user_input = input("Enter your message: ")
while user_input.lower() != "exit":
    agent.invoke({"message": [HumanMessage(content=user_input)]})
    user_input = input("Enter your message (or type 'exit' to quit): ")

