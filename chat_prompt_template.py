import os
from getpass import getpass
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts.chat import ChatPromptTemplate
import json


# ---------------------------------------------------------------------
# Environment Setup
# ---------------------------------------------------------------------

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("Enter your OpenAI API key: ")


chat_prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that generates company names"),
    ("human", "{text}")
])

result = chat_prompt_template.invoke({
    "text": "What would be a good company name for a company that makes colorful socks?"
})
model = ChatOpenAI(
    # Recommended: use environment variable for production
    api_key=os.environ.get("OPENAI_API_KEY"),
    model='gpt-4o-mini'
)
ai_llm_result = model.invoke(result)
print(ai_llm_result.content)
