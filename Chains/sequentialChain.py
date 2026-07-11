from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


model = ChatGroq(
    model="llama-3.3-70b-versatile"
)

prompt1 = PromptTemplate(

    template= ' Generate a report on the {topic}',
    input_variables=['topic']
)
prompt2 = PromptTemplate(
    template='generate a summary from the following \n{text}',
    input_variables=['text']

)

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 |model | parser

res =  chain.invoke({'topic':'Deep Learning'})

print(res)