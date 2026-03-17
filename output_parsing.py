import os
from getpass import getpass
from langchain_openai.chat_models import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
import json
import sys
from typing import List


# ---------------------------------------------------------------------
# Environment Setup
# ---------------------------------------------------------------------

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("Enter your OpenAI API key: ")

model = ChatOpenAI(
    model="gpt-4o-mini",
    # Recommended: use environment variable for production
    api_key=os.environ.get("OPENAI_API_KEY")
)

class Joke(BaseModel):
    setup: str = Field(description="The setup to the joke")
    punchline: str = Field(description="The punchline to the joke")

class Jokes(BaseModel):
    jokes: List[Joke] = Field(description="A list of jokes")

parser = PydanticOutputParser(pydantic_object=Joke)

template = "Answer the user query.\n{format_instructions}\n{query}"
system_message_prompt = SystemMessagePromptTemplate.from_template(template)
chat_prompt = ChatPromptTemplate.from_messages([system_message_prompt])

messages = chat_prompt.invoke({
    "query": "What is a really funny joke about Python programming?",
    "format_instructions": parser.get_format_instructions()
})
print(messages)

result = model.invoke(messages)

#json string parsing
try:
    joke_object = parser.parse(result.content)
    print(joke_object.setup)
    print(joke_object.punchline)
except Exception as e:
    print(e)

#Better way of doing it, rather than relying on prompting techniques more reliable results - the models ability to use json mode
structured_llm = model.with_structured_output(Joke)
result = structured_llm.invoke("What is a really funny joke about Python programming?")
print(result.punchline)
print(type(result))