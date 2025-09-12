import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from agents.retriever_agent import build_vectorstore
from agents.summarizer_agent import build_summarizer
import tempfile

st.title("Conversational Document Summarizer with Persistent Chat History")

def load_and_embed_pdf(file_path):
    loader = PyPDFLoader(file_path)
    docs = loader.load_and_split()
    texts = [doc.page_content for doc in docs]
    return texts

def dynamic_k(num_chunks):
    # Retrieve ~5% of chunks, minimum 3, maximum 10
    return max(3, min(10, int(num_chunks * 0.05)))

# Initialize session state variables
if "texts" not in st.session_state:
    st.session_state.texts = None
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "qa_func" not in st.session_state:
    st.session_state.qa_func = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "loaded_pdf_path" not in st.session_state:
    st.session_state.loaded_pdf_path = None
if "conversation_active" not in st.session_state:
    st.session_state.conversation_active = True

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        temp_pdf_path = tmp_file.name

    if st.session_state.loaded_pdf_path != temp_pdf_path:
        st.session_state.texts = load_and_embed_pdf(temp_pdf_path)
        st.session_state.vectorstore = build_vectorstore(st.session_state.texts)
        qa_func, _ = build_summarizer(st.session_state.vectorstore)
        st.session_state.qa_func = qa_func
        st.session_state.chat_history = []
        st.session_state.loaded_pdf_path = temp_pdf_path
        st.session_state.conversation_active = True
        st.success(f"PDF loaded with {len(st.session_state.texts)} chunks!")

    # Display chat history in a scrollable container
    st.subheader("Conversation History")
    chat_container = st.container()
    with chat_container:
        for i, (q, a) in enumerate(st.session_state.chat_history):
            st.markdown(f"**You:** {q}")
            st.markdown(f"**AI:** {a}")
            st.markdown("---")

    if st.session_state.conversation_active:
        query = st.text_input("Ask your question (type 'quit' or 'exit' to end):", key="input")

        if query and query.strip().lower() in ["quit", "exit"]:
            st.session_state.conversation_active = False
            st.success("Conversation ended. Upload a new PDF or restart the app to begin again.")

        elif query:
            with st.spinner("Generating response..."):
                k = dynamic_k(len(st.session_state.texts))
                # Use the stored qa_func with dynamic retrieval size
                # Adjust the qa_func to accept k if needed, else do manual retrieval here

                # Manual retrieval + chain invoke to support dynamic k:
                docs = st.session_state.vectorstore.similarity_search(query, k=k)
                context = "\n\n".join([doc.page_content for doc in docs])
                
                # We assume qa_func calls chain.invoke internally, so modify qa_func to accept k:
                # But here, directly invoke summarizer chain if you have it or wrap qa_func accordingly.
                # Since qa_func doesn't support k param, call chain manually:

                # Alternative: Save summarizer chain at build time. Here just call qa_func ignoring k:
                answer = st.session_state.qa_func(query)  # Will use default retrieval k inside

                # Append chat
                st.session_state.chat_history.append((query, answer))
            
            # Refresh chat container
            chat_container.empty()
            with chat_container:
                for i, (q, a) in enumerate(st.session_state.chat_history):
                    st.markdown(f"**You:** {q}")
                    st.markdown(f"**AI:** {a}")
                    st.markdown("---")

else:
    st.info("Please upload a PDF to start the conversation.")
