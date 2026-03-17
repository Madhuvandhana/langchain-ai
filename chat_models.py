import os
from getpass import getpass
from langchain_openai.chat_models import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
import json


# ---------------------------------------------------------------------
# Environment Setup
# ---------------------------------------------------------------------

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("Enter your OpenAI API key: ")

chat = ChatOpenAI(
    # Recommended: use environment variable for production
    api_key=os.environ.get("OPENAI_API_KEY"),
)

chat.invoke("Hello, how are you?")

text = "What would be a good company name for a company that makes colorful socks?"
messages = [HumanMessage(content=text)]
result = chat.invoke(messages)

print(result.content + ":" + json.dumps(result.response_metadata, indent=2))

text = "What would be a good company name for a company that makes colorful socks?"

#System message most respected among models
messages = [SystemMessage(content=text)]
result_sys = chat.invoke(messages)
print(result_sys.content)