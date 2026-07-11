from langchain_core.messages import ( SystemMessage, HumanMessage, AIMessage, FunctionMessage, ToolMessage )
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv

load_dotenv()   

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",  
    task="text-generation",
    pipeline_kwargs={"temperature": 0.5, "max_new_tokens": 200},    
)

model = ChatHuggingFace(llm=llm)

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content=" Tell me about langchain?")]

result = model.invoke(messages)

messages.append(AIMessage(content=result.content))

print(messages)