from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser,JsonOutputParser
from langchain_groq import ChatGroq
from langchain.output_parsers import StructuredOutputParser, ResponseSchema


load_dotenv()



model = ChatGroq(
    model="llama-3.3-70b-versatile"
)

schema =[
    ResponseSchema(name = 'fact_1', description = 'Fact 1 about the topic'),
]

parser = StructuredOutputParser()