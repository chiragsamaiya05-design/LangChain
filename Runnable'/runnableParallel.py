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
    template = 'Generate a tweet about {topic}',
    input_variables =['topic']
)

prompt2 = PromptTemplate(
    template = 'Generate a Linkedin post about {topic}',
    input_variables =['topic']
)


parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'tweet': RunnableSequence(prompt1,model1,parser),
    'Linkedin': RunnableSequence(prompt2,model1,parser) 

})

res = parallel_chain.invoke({'topic':'AI'})

print(res['tweet'])
print(res['Linkedin'])
