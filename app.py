import os
import streamlit as st
import pandas as pd
import tempfile
from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader
from agents.retriever_agent import build_vectorstore
from agents.summarizer_agent import build_summarizer

# ------------------------
# Streamlit Config
# ------------------------
st.set_page_config(page_title="RAG Chat (Optimized)", layout="wide")
st.title("Chat with PDFs, DOCX, TXT, and CSV (Optimized)")

# ------------------------
# Helpers
# ------------------------
def csv_to_chunked_documents(df: pd.DataFrame):
    docs = []
    for idx, row in df.iterrows():
        content = row.to_json()
        docs.append(Document(page_content=content, metadata={"row_index": idx}))
    return docs

def extract_answer(answer_obj):
    if isinstance(answer_obj, str):
        return answer_obj
    if isinstance(answer_obj, dict):
        if "result" in answer_obj: return answer_obj["result"]
        if "answer" in answer_obj: return answer_obj["answer"]
        if "choices" in answer_obj:
            try:
                return answer_obj["choices"][0]["message"]["content"]
            except Exception:
                return str(answer_obj)
    return str(answer_obj)

# ------------------------
# Cached Loaders
# ------------------------
@st.cache_data
def load_pdf(file_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmpf:
        tmpf.write(file_bytes)
        tmpf.flush()
        loader = PyPDFLoader(tmpf.name)
        return loader.load_and_split()

@st.cache_data
def load_docx(file_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmpf:
        tmpf.write(file_bytes)
        tmpf.flush()
        loader = UnstructuredWordDocumentLoader(tmpf.name)
        return loader.load_and_split()

@st.cache_data
def load_txt(file_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as tmpf:
        tmpf.write(file_bytes)
        tmpf.flush()
        loader = TextLoader(tmpf.name)
        return loader.load_and_split()

@st.cache_data
def load_csv(file_bytes):
    df = pd.read_csv(pd.io.common.BytesIO(file_bytes))
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str)
    return csv_to_chunked_documents(df)

# ------------------------
# Session State Initialization
# ------------------------
for key in ["documents", "vectorstore", "qa_func", "chat_history", "conversation_active", "pending_query", "uploaded_file_names"]:
    if key not in st.session_state:
        if key == "documents": st.session_state[key] = []
        elif key == "vectorstore": st.session_state[key] = None
        elif key == "qa_func": st.session_state[key] = None
        elif key == "chat_history": st.session_state[key] = []
        elif key == "conversation_active": st.session_state[key] = True
        elif key == "pending_query": st.session_state[key] = None
        elif key == "uploaded_file_names": st.session_state[key] = []

# ------------------------
# File Uploader (single)
# ------------------------
uploaded_files = st.file_uploader(
    "Upload PDF, DOCX, TXT, CSV (multiple allowed):",
    accept_multiple_files=True,
    type=["pdf", "docx", "txt", "csv"],
    key="main_file_uploader"
)

# Reset state only for new uploads
if uploaded_files:
    current_file_names = [f.name for f in uploaded_files]
    if current_file_names != st.session_state.uploaded_file_names:
        st.session_state.uploaded_file_names = current_file_names
        st.session_state.documents = []
        st.session_state.chat_history = []
        st.session_state.vectorstore = None
        st.session_state.qa_func = None
        st.session_state.pending_query = None

    # Load files into documents
    for file in uploaded_files:
        ext = file.name.split(".")[-1].lower()
        file.seek(0)
        data = file.read()
        if ext == "pdf":
            st.session_state.documents.extend(load_pdf(data))
        elif ext == "docx":
            st.session_state.documents.extend(load_docx(data))
        elif ext == "txt":
            st.session_state.documents.extend(load_txt(data))
        elif ext == "csv":
            st.session_state.documents.extend(load_csv(data))

    st.success(f"Loaded {len(st.session_state.documents)} document chunks.")

# ------------------------
# Build vectorstore once
# ------------------------
if st.session_state.documents and st.session_state.vectorstore is None:
    with st.spinner("Building vectorstore..."):
        st.session_state.vectorstore = build_vectorstore(st.session_state.documents)
        qa_func, _ = build_summarizer(st.session_state.vectorstore)
        st.session_state.qa_func = qa_func

# ------------------------
# Conversation History Display
# ------------------------
st.subheader("Conversation History")
for q, a in st.session_state.chat_history:
    st.markdown(f"**You:** {q}")
    st.markdown(f"**AI:** {a}")
    st.markdown("---")

# ------------------------
# Chat Input
# ------------------------
user_query = st.chat_input("Ask a question (type 'quit' or 'bye' to end):")

if user_query:
    if user_query.lower().strip() in ["quit", "bye"]:
        st.session_state.conversation_active = False
        st.success("Conversation ended.")
    else:
        st.session_state.pending_query = user_query

# ------------------------
# Process Pending Query
# ------------------------
if st.session_state.pending_query:
    query = st.session_state.pending_query
    st.session_state.pending_query = None
    with st.spinner("Generating answer..."):
        raw_answer = st.session_state.qa_func(query)
        answer = extract_answer(raw_answer)
        st.session_state.chat_history.append((query, answer))
    
    # Immediately display latest Q&A
    st.markdown(f"**You:** {query}")
    st.markdown(f"**AI:** {answer}")
    st.markdown("---")

    # Follow-up suggestions
    follow_ups = ["Can you elaborate?", "Summarize key findings.", "Are there any anomalies?"]
    st.markdown("### Related follow-up questions:")
    for idx, fup in enumerate(follow_ups):
        if st.button(fup, key=f"fup_{idx}"):
            st.session_state.pending_query = fup

elif not st.session_state.conversation_active:
    st.info("Conversation ended. Refresh or re-upload files to start a new chat.")

else:
    st.info("Upload documents to start chatting.")
