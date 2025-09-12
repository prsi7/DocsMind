## Conversational Document Summarizer with Persistent Chat History

An AI-powered PDF assistant built in Python using LangChain, Streamlit, FAISS, and HuggingFace embeddings, with support for local LLMs via LM Studio.
This app lets users upload a PDF and engage in an open-ended conversation with it — summarizing, extracting insights, and answering questions — just like ChatGPT, but focused on your documents.

## 🚀 Project Summary
🎯 Purpose

Give users a fast, interactive way to query, summarize, and ask follow-up questions about any PDF.

Maintain a persistent, scrollable chat history for review and context, enabling true multi-turn conversations.

## ✨ Key Features

📄 PDF Upload – Upload PDFs directly in the browser.

🔍 Text Extraction & Chunking – Extracts text and splits into manageable chunks for retrieval.

🧠 Embeddings & FAISS – Chunks embedded with HuggingFace models, indexed via FAISS for scalable similarity search.

💬 Conversational QA – LLM-powered answers based on retrieved document chunks.

📜 Live Chat History – All interactions shown as a scrollable chat, preserving context.

⏳ Session Persistence – Continue until user types quit or exit.

⚡ Dynamic Retrieval – Adapts number of chunks used depending on PDF size for high-quality answers.

## 🛠 Tech Stack

Python – Core language

Streamlit – Browser-based UI (chat interface & file upload)

LangChain – Agents, loaders, and conversation chains

FAISS – Vector database for similarity search

HuggingFace Sentence Transformers – Embeddings

LM Studio – Runs local / compatible LLMs

## 🖥 User Workflow

Upload a PDF.

Ask any question about the document.

Get contextualized answers & summaries from relevant chunks.

Review persistent chat history for context.

Continue as long as needed (exit with quit or exit).

## 💡 Use Cases

Quickly summarize large reports, CVs, research papers.

Ask specific questions to extract data or insights.

Navigate documents nonlinearly – ask anything at any time, keep context.
