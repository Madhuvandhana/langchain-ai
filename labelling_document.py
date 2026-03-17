import os
from getpass import getpass
import nest_asyncio

nest_asyncio.apply()

from langchain_community.document_loaders import SitemapLoader
from langchain_openai.chat_models import ChatOpenAI
from pydantic import BaseModel, Field
import pandas as pd

# ---------------------------------------------------------------------
# Environment Setup
# ---------------------------------------------------------------------

os.environ["USER_AGENT"] = "LangChain-Summarizer/1.0"

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("Enter your OpenAI API key: ")

# ---------------------------------------------------------------------
# Load Documents
# ---------------------------------------------------------------------

sitemap_loader = SitemapLoader(web_path="https://understandingdata.com/sitemap.xml")
sitemap_loader.requests_per_second = 5
docs = sitemap_loader.load()

# ---------------------------------------------------------------------
# Schema (Pydantic v2)
# ---------------------------------------------------------------------

class TaggingSchema(BaseModel):
    sentiment: str = Field(description="Sentiment of the text")
    aggressiveness: int = Field(description="Aggressiveness score (0-10)")
    primary_topic: str = Field(description="Main topic of the document")

# ---------------------------------------------------------------------
# LLM Setup
# ---------------------------------------------------------------------

llm = ChatOpenAI(
    temperature=0,
    model="gpt-4o-mini"
)

structured_llm = llm.with_structured_output(
    TaggingSchema,
    method="json_schema",  
    strict=True
)

# ---------------------------------------------------------------------
# Processing Loop
# ---------------------------------------------------------------------

results = []

for index, doc in enumerate(docs[0:10]):
    print(f"Processing doc {index + 1}")

    try:
        chain_result = structured_llm.invoke(doc.page_content)

        # Direct Pydantic v2 usage
        results.append(chain_result.model_dump())

    except Exception as e:
        print(f"Error processing doc {index + 1}: {e}")
        results.append({
            "sentiment": None,
            "aggressiveness": None,
            "primary_topic": None
        })

# ---------------------------------------------------------------------
# Convert to DataFrame
# ---------------------------------------------------------------------

df = pd.DataFrame(results)

# Attach URLs
df["url"] = [doc.metadata.get("source", "") for doc in docs[0:10]]

# ---------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------

print(df.head())