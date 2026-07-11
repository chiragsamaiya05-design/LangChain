from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.messages import (
    SystemMessage, HumanMessage, AIMessage, FunctionMessage, ToolMessage    )

chat_template = ChatPromptTemplate.from_messages([
    ('system', "you are a helpful customer support agent."),
    MessagesPlaceholder(variable_name="chat_history"),
    ('human', '{query}'),])

chat_history = []

with open("chat_history.txt", "r") as f:
    chat_history.extend(f.readlines())

print(chat_history)

prompt = chat_template.invoke({'query': HumanMessage(content='What is the status of my order?'), 'chat_history': chat_history})

print(prompt)
