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
    template = 'Write a joke about{topic}',
    input_variables = ['topic']
)

parser = StrOutputParser()

def wordCount(text):
    return len(text.split())

jokeGenChain = RunnableSequence(prompt1,model1,parser)

parallelChain = RunnableParallel({
    'joke':RunnablePassthrough(),
    'wordCount':RunnableLambda((lambda x: len(x.split()) ))
})

final_chain = RunnableSequence(jokeGenChain,parallelChain)

res = final_chain.invoke({'topic':'AI'})

print(res['joke'])
print(res['wordCount'])
