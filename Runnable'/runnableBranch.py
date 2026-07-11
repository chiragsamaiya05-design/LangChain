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

model1= ChatGroq(
    model="llama-3.3-70b-versatile"
)

prompt1 = PromptTemplate(
    template='Write detailed report on {topic}',
    input_variables= ['topic']
)

prompt2 = PromptTemplate(
    template=' Summarize the following text \n {text}',
    input_variables=['text']
)
parser = StrOutputParser()

reportGenChain = RunnableSequence(prompt1,model1,parser)

branchChain = RunnableBranch(
    (lambda x : len(x.split())>50, RunnableSequence(prompt2,model1,parser)),
    RunnablePassthrough()

)

finalChain = RunnableSequence(reportGenChain,branchChain)

res = finalChain.invoke({'topic':'Deep Learning'})

print(res)