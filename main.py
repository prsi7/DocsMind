import sys
import os

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from langchain.document_loaders import PyPDFLoader
from agents.retriever_agent import build_vectorstore
from agents.summarizer_agent import build_summarizer

# Path to your PDF file
pdf_path = "P:/Agentic_ai_project/research_ai/data/my_docs/Praveen_AI_ENGINEER.pdf"

# Load and split PDF into documents (list of strings)
loader = PyPDFLoader(pdf_path)
docs = loader.load_and_split()
texts = [doc.page_content for doc in docs]

# Build vectorstore from list of text chunks
vectorstore = build_vectorstore(texts)

# Build summarizer QA function
summarizer = build_summarizer(vectorstore)

# Example query
query = "Give me a summary of this document."

# Run the QA chain (call summarizer function directly)
result = summarizer(query)

print("\n=== Summary ===\n")
print(result)
