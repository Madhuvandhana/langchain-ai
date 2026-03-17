import os
from getpass import getpass

from langchain_openai import ChatOpenAI
from bs4 import BeautifulSoup
from langchain_community.document_loaders import TextLoader
import requests
from langchain.chains.summarize import load_summarize_chain

# ---------------------------------------------------------------------
# Environment Setup
# ---------------------------------------------------------------------

os.environ["USER_AGENT"] = "LangChain-Summarizer/1.0"   
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("Enter your OpenAI API key: ")

# Get this file and save it locally:
url = "https://github.com/hammer-mt/thumb/blob/master/README.md"

# Save it locally:
r = requests.get(url)

# Extract the text from the HTML:
soup = BeautifulSoup(r.text, 'html.parser')
text = soup.get_text()

with open("README.md", "w") as f:
    f.write(text)

loader = TextLoader('README.md')
docs = loader.load()

from langchain_core.documents import Document
[ Document(page_content='test', metadata={'test': 'test'}) ]

# Split the text into sentences: series of characters recursively, split adheres to specific chunk size, overlap, length function, is it separated or not
#as we increase the overlap there are larger number of chunks(less likely to loose information)
from langchain.text_splitter import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    # Set a really small chunk size, just to show.
    chunk_size = 300,
    chunk_overlap  = 50,
    length_function = len,
    is_separator_regex = False,
)

final_docs = text_splitter.split_documents(loader.load())

print(f"Docs: {final_docs}, Count: {len(final_docs)}")

#This will use a mapped reduce summary to create individual summaries on each document after it's done that it will do the reduced summary
# chat = ChatOpenAI()

# chain = load_summarize_chain(llm=chat, chain_type="map_reduce")
# chain.invoke({
#     "input_documents": final_docs,
# })
