from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser,JsonOutputParser,PydanticOutputParser
from langchain_groq import ChatGroq
from pydantic import BaseModel,Field

load_dotenv()



model = ChatGroq(
    model="llama-3.3-70b-versatile"
)

class Person(BaseModel):

    name:  str = Field(description='Name of the Person')
    age: int = Field(gt=18,description='age of the Person')
    city:str = Field(description='City of the Person')


parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template='Generate the name,age and of the frictional{place}person \n {format_instruction}',
    input_variables=['place'],
    partial_variables={'format_instruction':parser.get_format_instructions()}

)

prompt = template.invoke({'place':'indian'})

res = model.invoke(prompt)

final_res =parser.parse(res.content)

print(final_res)
