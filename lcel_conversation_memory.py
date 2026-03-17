from langchain_core.runnables import RunnableMap, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_openai.chat_models import ChatOpenAI
import os
from typing import List, Union
from operator import itemgetter
from langchain.memory import ConversationBufferMemory
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import lcel_conversation_history as lcelhis


memory = ConversationBufferMemory(
    return_messages=True, output_key="answer", input_key="question"
)

# First we add a step to load memory
# This adds a "memory" key to the input object
loaded_memory = RunnablePassthrough.assign(
    chat_history=RunnableLambda(memory.load_memory_variables) | itemgetter("history"),
)
# Now we calculate the standalone question
standalone_question = {
    "standalone_question": {
        "question": lambda x: x["question"],
        "chat_history": lambda x: lcelhis._format_chat_history(x["chat_history"]),
    }
    | lcelhis.CONDENSE_QUESTION_PROMPT
    | ChatOpenAI(temperature=0)
    | StrOutputParser(),
}
# Now we retrieve the documents

# This is REALLY IMPORTANT as the chain above becomes StrOutputParser() so it will only have one key, which gets passed to the retriever!
retrieved_documents = {
    "docs": itemgetter("standalone_question") | lcelhis.retriever,
    "question": lambda x: x["standalone_question"],
}
# Now we construct the inputs for the final prompt
final_inputs = {
    "context": lambda x: lcelhis._combine_documents(x["docs"]),
    "question": itemgetter("question"),
}
# And finally, we do the part that returns the answers
answer = {
    "answer": final_inputs | lcelhis.ANSWER_PROMPT | ChatOpenAI(),
    "docs": itemgetter("docs"),
}
# And now we put it all together!
final_chain = loaded_memory | standalone_question | retrieved_documents | answer 

inputs = {"question": "where did James Phoenix work?"}
result = final_chain.invoke(inputs)
print(result)

memory.save_context(inputs, {"answer": result["answer"].content})

memory.load_memory_variables({})