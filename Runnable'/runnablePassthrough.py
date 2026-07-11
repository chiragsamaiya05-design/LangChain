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

model= ChatGroq(
    model="llama-3.3-70b-versatile"
)

prompt1 = PromptTemplate(
    template = 'Write a joke about{topic}',
    input_variables = ['topic']
)

prompt2 = PromptTemplate(
    template = ' Explain the following joke in detail {text}',
    input_variables = ['text']
)

parser = StrOutputParser()
jokeGenChain = RunnableSequence(prompt1,model,parser)

parallelChain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'explanation': RunnableSequence(jokeGenChain,prompt2,model,parser)
})

final_chain = RunnableSequence(jokeGenChain ,parallelChain)


res = final_chain.invoke({'topic':'AI'})

print(res['joke'])
print(res['explanation'])   