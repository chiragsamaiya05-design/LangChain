from langchain_community.document_loaders import TextLoader
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

loader = TextLoader(r'C:\Users\chira\langChain\DocumentLoaders\cricket.txt',
                    encoding="utf-8")


docs = loader.load()

model = ChatGroq(
    model="llama-3.3-70b-versatile"
)

prompt = PromptTemplate(
    template='Write a summary for the following poem \n {poem}',
    input_variables=['poem']
)

parser = StrOutputParser()

chain = prompt | model | parser

res = chain.invoke({'poem':docs[0].page_content})

print(res)

