import os
from getpass import getpass
from langchain_openai.chat_models import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
import json
import sys


# ---------------------------------------------------------------------
# Environment Setup
# ---------------------------------------------------------------------

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("Enter your OpenAI API key: ")

model = ChatOpenAI(
    # Recommended: use environment variable for production
    api_key=os.environ.get("OPENAI_API_KEY"),
    streaming=True
)

for chunk in model.stream("What is the capital of the moon?"):
    print(chunk.content, end='', flush=True)
    sys.stdout.flush()

for chunk in model.stream([HumanMessage(content="What is the capital of the moon?")]):
    print(chunk.content, end='', flush=True)
    sys.stdout.flush()
