from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def build_vectorstore(documents):
    """
    Builds a FAISS vectorstore from a list of LangChain Document objects by embedding their text.
    Now uses the latest HuggingFaceEmbeddings import as required by LangChain.
    """
    # Extract just the text from each LangChain Document for embedding
    texts = [doc.page_content for doc in documents]

    # Initialize the embedding model (adjust model_name if you wish)
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Build the FAISS vectorstore using the extracted text and embedding model
    vectorstore = FAISS.from_texts(texts, embedding_model)
    return vectorstore
