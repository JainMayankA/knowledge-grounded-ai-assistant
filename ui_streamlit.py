import requests
import streamlit as st
from typing import Dict, List


API_URL = "http://127.0.0.1:8000/ask"
REINDEX_URL = "http://127.0.0.1:8000/reindex"
DOCUMENTS_URL = "http://127.0.0.1:8000/documents"
APP_TITLE = "Knowledge-Grounded AI Assistant"
APP_SUBTITLE = (
    "A personal AI engineering project for grounded document question answering "
    "with FastAPI, FAISS, and OpenAI."
)
EXAMPLE_QUESTIONS = [
    "Summarize the main ideas in the uploaded document.",
    "What are the key technical concepts mentioned here?",
    "Give me a concise answer with citations.",
]


st.set_page_config(page_title="RAG Chat Assistant", page_icon="RAG", layout="wide")

st.title(APP_TITLE)
st.caption(APP_SUBTITLE)


if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_documents" not in st.session_state:
    st.session_state.indexed_documents = None


def refresh_indexed_documents() -> None:
    try:
        res = requests.get(DOCUMENTS_URL, timeout=30)
        res.raise_for_status()
        st.session_state.indexed_documents = res.json()
    except Exception:
        st.session_state.indexed_documents = None


with st.sidebar:
    st.header("Workspace")

    top_k = st.slider("Retrieval Depth", min_value=1, max_value=10, value=3, step=1)
    show_sources = st.checkbox("Show citations and sources", value=True)
    show_source_text = st.checkbox("Show full retrieved chunks", value=False)
    enable_chat_memory = st.checkbox(
        "Include recent chat history in the prompt",
        value=False,
    )

    st.divider()
    st.info(
        "How to use:\n"
        "1. Upload .txt or text-based .pdf files.\n"
        "2. Build the knowledge base.\n"
        "3. The app keeps bundled sample docs plus your uploads together.\n"
        "4. Ask grounded questions and inspect citations."
    )

    st.divider()
    st.subheader("Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload .txt or text-based .pdf files",
        type=["txt", "pdf"],
        accept_multiple_files=True,
    )

    if st.button("Build Knowledge Base", use_container_width=True):
        if not uploaded_files:
            st.warning("Upload at least one .txt or .pdf file before building the index.")
        else:
            with st.spinner("Uploading files and rebuilding the knowledge base..."):
                try:
                    files = [
                        ("files", (uploaded_file.name, uploaded_file.getvalue(), "text/plain"))
                        for uploaded_file in uploaded_files
                    ]
                    res = requests.post(REINDEX_URL, files=files, timeout=300)
                    res.raise_for_status()
                    data = res.json()
                    refresh_indexed_documents()
                    st.success(
                        f"{data['message']} Indexed {data['doc_count']} documents "
                        f"into {data['chunk_count']} chunks."
                    )
                except Exception as e:
                    st.error(f"Knowledge base build failed: {e}")

    st.caption(
        "Uploads are stored in data/uploads. Rebuilding combines bundled sample docs "
        "with your uploaded files. Text-based PDFs are supported."
    )

    if st.button("Refresh Indexed Documents", use_container_width=True):
        refresh_indexed_documents()

    indexed_summary = st.session_state.indexed_documents
    with st.expander("Indexed Documents", expanded=False):
        if indexed_summary:
            st.caption(
                f"Documents: {indexed_summary['document_count']} | "
                f"Chunks: {indexed_summary['chunk_count']}"
            )
            for document in indexed_summary.get("documents", []):
                st.markdown(f"**{document['doc_id']}**")
                st.caption(f"Source: {document['source']}")
                st.caption(f"Chunks: {document['chunk_count']}")
                st.divider()
        else:
            st.caption("No indexed document summary available yet. Click refresh after the API is running.")

    st.divider()
    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("Backend API:")
    st.code(API_URL)
    st.markdown("Index Build Endpoint:")
    st.code(REINDEX_URL)
    st.markdown("Documents Endpoint:")
    st.code(DOCUMENTS_URL)


def format_chat_history(messages: List[Dict]) -> str:
    """
    Convert chat history to a compact text block to send as extra context.
    """
    lines = []
    for message in messages[-8:]:
        role = message["role"].upper()
        lines.append(f"{role}: {message['content']}")
    return "\n".join(lines)


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if not st.session_state.messages:
    st.markdown("### Start with one of these prompts")
    for prompt in EXAMPLE_QUESTIONS:
        st.markdown(f"- {prompt}")


user_input = st.chat_input("Ask a question about your indexed documents")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving context and generating answer..."):
            try:
                question = user_input
                if enable_chat_memory and len(st.session_state.messages) > 1:
                    history_block = format_chat_history(st.session_state.messages[:-1])
                    question = (
                        f"Conversation history:\n{history_block}\n\n"
                        f"User question:\n{user_input}"
                    )

                payload = {"question": question, "top_k": int(top_k)}
                res = requests.post(API_URL, json=payload, timeout=90)
                res.raise_for_status()
                data = res.json()

                answer = data.get("answer", "").strip() or "No answer returned."
                sources = data.get("sources", [])

                st.markdown(answer)

                if show_sources:
                    with st.expander("Retrieved Sources", expanded=False):
                        for i, source in enumerate(sources, start=1):
                            doc_id = source.get("doc_id")
                            chunk_id = source.get("chunk_id")
                            src = source.get("source")
                            score = source.get("distance", source.get("score"))

                            st.markdown(f"**{i}. {doc_id} | {chunk_id}**")
                            st.caption(f"Source: {src}")
                            st.caption(f"Score/Distance: {score}")

                            if show_source_text:
                                st.markdown(source.get("text", ""))
                            else:
                                preview = source.get("text", "")[:250] + "..."
                                st.markdown(preview)

                            st.divider()

                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"API Error: {e}")
