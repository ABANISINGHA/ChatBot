
import os
from dotenv import load_dotenv
load_dotenv()
import streamlit as st
from streamlit_chat import message
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory

# Streamlit UI setup
st.set_page_config(page_title="Gemini Chatbot", layout="centered")
st.title("🤖 Gemini Chatbot with Memory")

# Session ID for memory
SESSION_ID = "chat-session"

# Language selection
input_language = st.selectbox("Input Language", ["English", "Hindi", "Telugu", "Spanish"])
output_language = st.selectbox("Output Language", ["English", "Hindi", "Telugu", "Spanish"])
user_input = st.text_input("You:", placeholder="Type your message here...")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")  # Replace with your actual key
# Gemini LLM setup
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY  # Replace with your actual key
)

# Prompt template with memory placeholder
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that translates {input_language} to {output_language}."),
    MessagesPlaceholder(variable_name="messages"),
    ("human", "{input}")
])

# Chain setup
chain = prompt | llm

# Memory store
store = {}

def get_memory(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# Wrap chain with memory
chain_with_history = RunnableWithMessageHistory(
    chain,
    get_memory,
    input_messages_key="input",
    history_messages_key="messages"
)

# Handle user input
if user_input:
    result = chain_with_history.invoke(
        {
            "input_language": input_language,
            "output_language": output_language,
            "input": user_input
        },
        config={"configurable": {"session_id": SESSION_ID}}
    )

    # Display chat history
    history = get_memory(SESSION_ID).messages
    for msg in history:
        if msg.type == "human":
            message(msg.content, is_user=True)
        elif msg.type == "ai":
            message(msg.content)
