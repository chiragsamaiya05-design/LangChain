from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",  # ✅ Standard HF model
    task="text-generation",
    pipeline_kwargs={"temperature": 0.5, "max_new_tokens": 100}  # ✅ use pipeline_kwargs
)

model = ChatHuggingFace(llm=llm)

res = model.invoke("What is the capital of India?")
print(res.content)




