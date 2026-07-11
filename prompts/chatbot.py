from langchain_huggingface import (
    HuggingFaceEndpoint,
    ChatHuggingFace,
    HuggingFacePipeline
)
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    FunctionMessage,
    ToolMessage
)
from dotenv import load_dotenv    
import os  

load_dotenv()
llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",  
    task="text-generation",
    pipeline_kwargs={"temperature": 0.5, "max_new_tokens": 200,"max_length": None},    
)
chat_history = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content=" Tell me about langchain?")
]


model = ChatHuggingFace(llm=llm)

while True:
    user_input = input("you: ")
    if user_input.lower() == "exit":
        break
    chat_history.append(HumanMessage(content=user_input))
    response = model.invoke(chat_history)
    chat_history.append(AIMessage(content=response.content))
    print("Chatbot: ", response.content)
print("Chat history: ", chat_history)