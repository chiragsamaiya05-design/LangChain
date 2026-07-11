from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from pydantic import BaseModel ,Field
from langchain_core.output_parsers import PydanticOutputParser
from typing  import Literal
from langchain_core.runnables import (
    RunnableSequence,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    RunnableBranch,
)

load_dotenv()

prompt1 = PromptTemplate(
    template = 'Write a joke about{topic}',
    input_variables = ['topic']
)

prompt2 = PromptTemplate(
    template = ' Explain the following joke in detail {text}',
    input_variables = ['text']
)

model = ChatGroq(
    model="llama-3.3-70b-versatile"
)

parser = StrOutputParser()

chain = RunnableSequence(prompt1,model,parser,prompt2,model,parser)

res =chain.invoke({'topic':'AI'})

print(res)