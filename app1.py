import os
from dotenv import load_dotenv

import streamlit as st
from streamlit_chat import message
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.memory import ChatMessageHistory

# Streamlit UI setup
st.set_page_config(page_title="Gemini Chatbot", layout="centered")
st.title("🤖 Gemini Chatbot with Memory")

# Session state for chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = ChatMessageHistory()

# Language selection
input_language = st.selectbox("Input Language", ["English", "Hindi", "Telugu", "Spanish"])
output_language = st.selectbox("Output Language", ["English", "Hindi", "Telugu", "Spanish"])
user_input = st.text_input("You:", placeholder="Type your message here...")
google_api_key = os.getenv("GOOGLE_API_KEY")
# Gemini LLM setup
llm = ChatGoogleGenerativeAI(
    model="gemini-pro",
    google_api_key= google_api_key  # Replace with your actual key
)

# Prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that translates {input_language} to {output_language}."),
    ("human", "{input}")
])

# Chain with memory
chain = prompt | llm
chain_with_history = RunnableWithMessageHistory(
    chain,
    lambda session_id: st.session_state.chat_history,
    input_messages_key="input"
)

# Handle user input
if user_input:
    result = chain_with_history.invoke(
        {
            "input_language": input_language,
            "output_language": output_language,
            "input": user_input
        },
        config={"configurable": {"session_id": "chat-session"}}
    )

    # Save messages manually
    st.session_state.chat_history.add_user_message(user_input)
    st.session_state.chat_history.add_ai_message(result.content)

# Display chat history
for msg in st.session_state.chat_history.messages:
    if isinstance(msg, HumanMessage):
        message(msg.content, is_user=True)
    elif isinstance(msg, AIMessage):
        message(msg.content)
