from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser,JsonOutputParser
from langchain_groq import ChatGroq

load_dotenv()



model = ChatGroq(
    model="llama-3.3-70b-versatile"
)

parser = JsonOutputParser()

template = PromptTemplate(
    template='Give me the name,age,and city of a frictional person \n {format_instruction}',
    input_variables=[],
    partial_variables={'format_instruction':parser.get_format_instructions()}
)

prompt1 = template.format()

res = model.invoke(prompt1)

final = parser.parse(res.content)

print(final)
print(type(final))