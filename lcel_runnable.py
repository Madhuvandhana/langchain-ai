# LangChain Expression Language
import os
from getpass import getpass
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables import RunnableParallel
import json


# ---------------------------------------------------------------------
# Environment Setup
# ---------------------------------------------------------------------

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass("Enter your OpenAI API key: ")


print(type(RunnableLambda(lambda x: x + 1))) # <class 'langchain.schema.runnable.RunnableLambda'>
chain = RunnableLambda(lambda x: x + 1)
result = chain.invoke(1)
print(result)
sequence = RunnableLambda(lambda x: x + 1) | (lambda x: x * 2)

print(type(sequence)) # <class 'langchain.schema.runnable.RunnableSequence'>
print('\n\n---')
print(sequence.invoke(1)) # 4
sequence.batch([1, 2, 3]) # [4, 6, 8]

sequence = RunnableLambda(lambda x: x + 1) | {
    "mul_2": RunnableLambda(lambda x: x * 2),
    "mul_5": RunnableLambda(lambda x: x * 5),
}
print(sequence.invoke(1))

sequence = RunnableLambda(lambda x: x + 1) | {
    'mul_2': RunnableLambda(lambda x: x * 2),
    'mul_5': RunnableLambda(lambda x: x * 5)
} | RunnableLambda(lambda x: x['mul_2'] + x['mul_5'])
print(sequence.invoke(1)) # {'mul_2': 4, 'mul_5': 10}

parallel = RunnableParallel({
    'mul_2': RunnableLambda(lambda x: x * 2),
    'mul_5': RunnableLambda(lambda x: x * 5)
})

# This is a dictionary, however it will be composed with other runnables when used in a sequence:
parallel_two = {
    'mul_2': RunnableLambda(lambda x: x['input_one'] * 2),
    'mul_5': RunnableLambda(lambda x: x['input_two'] * 5)
}

print(type(parallel)) # <class 'langchain.schema.runnable.RunnableParallel'>
print(type(parallel_two)) # <class 'dict'>

chain = parallel | RunnableLambda(lambda x: x['mul_2'] + x['mul_5'])
print(chain.invoke(5))
second_chain = parallel_two | RunnableLambda(lambda x: x['mul_2'] + x['mul_5'])
print(second_chain.invoke({'input_one': 5, 'input_two': 10}))

parallel = RunnableParallel({
    'mul_2': RunnableLambda(lambda x: x * 2),
    'mul_5': RunnableLambda(lambda x: x * 5)
})

# This is bad practice:
test = lambda x : x + 1  | parallel
print(test)
#test.invoke(5) #AttributeError: 'function' object has no attribute 'invoke'

# This is good practice:
test = RunnableLambda(lambda x: x + 1) | parallel
print(test)
test.invoke(5)

parallel = RunnableParallel({
    'item_one': RunnableLambda(lambda x: f"Hello {x['name']} "),
    'item_two': RunnableLambda(lambda x: 'Welcome to the World!')
})

def combine(x):
    return x['item_one'] + x['item_two']

parallel_chain_example = parallel | combine
print(parallel_chain_example.invoke({'name': "James"}))

lambda_example = RunnableLambda(lambda x: {'item_one': 'Hello ', 'item_two': 'World'})
lambda_chain_example = lambda_example | combine
print(lambda_chain_example.invoke({}))

#Output:
# <class 'langchain_core.runnables.base.RunnableLambda'>
# 2
# <class 'langchain_core.runnables.base.RunnableSequence'>


# ---
# 4
# {'mul_2': 4, 'mul_5': 10}
# 14
# <class 'langchain_core.runnables.base.RunnableParallel'>
# <class 'dict'>
# 35
# 60
# Hello James Welcome to the World!
# Hello World


