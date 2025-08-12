import getpass
import os
from dotenv import load_dotenv

load_dotenv()

if "GOOGLE_API_KEY" not in os.environ:
    os.environ["GOOGLE_API_KEY"] =  getpass.getpass("Enter your Google AI API key: ")
else:
    os.environ["GOOGLE_API_KEY"] = os.getenv('GOOGLE_API_KEY')
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
    # other params...
)

# messages = [
#     (
#         "system",
#         "You are a helpful assistant that translates English to French. Translate the user sentence.",
#     ),
#     ("human", "I love programming."),
# ]
# ai_msg = llm.invoke(messages)
# print(ai_msg.content)

from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant that translates {input_language} to {output_language}.",
        ),
        ("human", "{input}"),
    ]
)

# chain = prompt | llm
# result = chain.invoke(
#     {
#         "input_language": "English",
#         "output_language": "Telegu",
#         "input": "I love programming.",
#     }
# )

# print(result.content)


memory = ConversationBufferMemory(return_messages=True)

# Step 4: Create the conversation chain
chain = ConversationChain(
    llm=llm,
    prompt=prompt,
    memory=memory
)

# Step 5: Invoke the chain
result = chain.invoke({
    "input_language": "English",
    "output_language": "English",
    "input": "I love programming."
})

print(result.content)  # or result.content depending on the LLM wrapper
