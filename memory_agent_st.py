import streamlit as st
from typing import TypedDict, List, Union
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
import os

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY
)

class AgentState(TypedDict):
    message: List[Union[HumanMessage, AIMessage]]

def process(state: AgentState) -> AgentState:
    response = llm.invoke(state["message"])
    state["message"].append(AIMessage(content=response.content))
    return state

graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)
agent = graph.compile()

st.title("Conversational Agent with Memory")

if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []

user_input = st.text_input("Enter your message:")

if st.button("Send"):
    if user_input:
        st.session_state.conversation_history.append(HumanMessage(content=user_input))
        result = agent.invoke({"message": st.session_state.conversation_history})
        st.session_state.conversation_history = result["message"]

st.subheader("Conversation History")
for msg in st.session_state.conversation_history:
    if isinstance(msg, HumanMessage):
        st.markdown(f"**You:** {msg.content}")
    elif isinstance(msg, AIMessage):
        st.markdown(f"**AI:** {msg.content}")