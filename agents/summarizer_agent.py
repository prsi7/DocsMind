import sys
import os

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

def build_summarizer(vectorstore, model_name="gpt-oss-20b", temperature=0.0):
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="Answer the question based on the context:\n\nContext: {context}\nQuestion: {question}\nAnswer:"
    )
    llm = ChatOpenAI(
        model_name=model_name,
        openai_api_base="http://127.0.0.1:1234/v1",
        openai_api_key="not-needed",
        temperature=temperature
    )
    chain = prompt | llm | StrOutputParser()

    def qa(query: str, k=3):
        docs = vectorstore.similarity_search(query, k=k)
        context = "\n\n".join([doc.page_content for doc in docs])
        return chain.invoke({"context": context, "question": query})

    return qa, chain
