import os
from getpass import getpass

from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import CharacterTextSplitter

from langchain_core.prompts import PromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain

# ---------------------------------------------------------------------
# Environment Setup
# ---------------------------------------------------------------------

os.environ["USER_AGENT"] = "LangChain-Summarizer/1.0"   
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("Enter your OpenAI API key: ")

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# ---------------------------------------------------------------------
# Load webpage
# ---------------------------------------------------------------------

loader = WebBaseLoader(
    "https://lilianweng.github.io/posts/2023-06-23-agent/"
)

docs = loader.load()

# ---------------------------------------------------------------------
# Split documents
# ---------------------------------------------------------------------

text_splitter = CharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=1000,
    chunk_overlap=0
)

split_docs = text_splitter.split_documents(docs)

# ---------------------------------------------------------------------
# Simple STUFF summarization
# ---------------------------------------------------------------------

summary_prompt = PromptTemplate.from_template("""
Write a concise summary of the following text:

{context}
""")

stuff_chain = create_stuff_documents_chain(llm, summary_prompt)

result = stuff_chain.invoke({"context": split_docs})

print("\nSUMMARY (Stuff Chain):\n")
print(result)

#Different approach: Map Reduce pattern
#Pros: Faster ways to get summary
#cons: Pages don't remember each other
# ---------------------------------------------------------------------
# Map Step
# ---------------------------------------------------------------------

map_prompt = PromptTemplate.from_template(
"""
The following is a document chunk:

{text}

Identify the main themes.
"""
)

map_chain = map_prompt | llm

mapped_summaries = []

for doc in split_docs:
    response = map_chain.invoke({"text": doc.page_content})
    mapped_summaries.append(response.content)

# ---------------------------------------------------------------------
# Reduce Step
# ---------------------------------------------------------------------

reduce_prompt = PromptTemplate.from_template(
"""
The following are summaries of documents:

{doc_summaries}

Distill them into a final consolidated summary of the main themes.
"""
)

reduce_chain = reduce_prompt | llm

final_summary = reduce_chain.invoke(
    {"doc_summaries": "\n\n".join(mapped_summaries)}
)

print("\nFINAL MAP-REDUCE SUMMARY:\n")
print(final_summary.content)

#Takes a lot longer than map reduce. Map reduce run each summarization independently whilst refine has to sequential series of steps, steps lead to a refined summary
#Page 1 --> Page 2(refine) --> Page 3(refine)

prompt_template = """Write a concise summary of the following:
{text}
CONCISE SUMMARY:"""
prompt = PromptTemplate.from_template(prompt_template)

refine_template = (
    "Your job is to produce a final summary\n"
    "We have provided an existing summary up to a certain point: {existing_answer}\n"
    "We have the opportunity to refine the existing summary"
    "(only if needed) with some more context below.\n"
    "------------\n"
    "{text}\n"
    "------------\n"
    "Given the new context, refine the original summary"
    "If the context isn't useful, return the original summary."
)
refine_prompt = PromptTemplate.from_template(refine_template)
chain = load_summarize_chain(
    llm=llm,
    chain_type="refine",
    question_prompt=prompt,
    refine_prompt=refine_prompt,
    return_intermediate_steps=True,
    input_key="input_documents",
    output_key="output_text",
)
result = chain({"input_documents": split_docs}, return_only_outputs=True)