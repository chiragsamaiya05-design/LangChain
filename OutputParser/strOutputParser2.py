from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

load_dotenv()



model = ChatGroq(
    model="llama-3.3-70b-versatile"
)


#1st prompt -> detail report

template1 = PromptTemplate(
    template='Write a detailed report on {topic}',
    input_variables=['topic']
)

template2 = PromptTemplate(
    template='Write a 5 line summary on the following text.\n{text}',
    input_variables=['text']
)

parser = StrOutputParser() 

chain = template1 | model | parser | template2 | model | parser

res =chain.invoke({'topic': 'Black hole'})

print(res)