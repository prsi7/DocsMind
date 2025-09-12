from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage

# Connect to LM Studio
llm = ChatOpenAI(
    model_name="gpt-oss-20b",
    openai_api_base="http://127.0.0.1:1234/v1",  # LM Studio endpoint
    openai_api_key="not-needed",
    temperature=0
)

query = "Hello! Summarize LangChain in one sentence."

# Use HumanMessage
response = llm([HumanMessage(content=query)])

# response is an AIMessage object
print(response.content)
