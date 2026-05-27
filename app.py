"""Streamlit UI for the beginner-friendly RAG chatbot."""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from rag_bot.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DEFAULT_TOP_K
from rag_bot.document_loader import load_documents
from rag_bot.rag_chain import RAGChatbot
from rag_bot.text_splitter import split_documents


st.set_page_config(page_title="RAG Chatbot", page_icon="💬", layout="wide")


def inject_styles() -> None:
    """Add a more polished visual theme with subtle motion."""

    st.markdown(
        """
        <style>
        :root {
            --bg-0: #07111f;
            --bg-1: #0d1b2a;
            --bg-2: #10253f;
            --surface: rgba(13, 27, 42, 0.72);
            --surface-strong: rgba(10, 20, 33, 0.92);
            --border: rgba(255, 255, 255, 0.10);
            --text: #f3f7ff;
            --muted: rgba(243, 247, 255, 0.72);
            --accent: #57d1ff;
            --accent-2: #7c8cff;
            --accent-3: #ffb86b;
            --success: #71e3b1;
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(87, 209, 255, 0.16), transparent 30%),
                radial-gradient(circle at top right, rgba(124, 140, 255, 0.20), transparent 26%),
                linear-gradient(180deg, var(--bg-0) 0%, var(--bg-1) 45%, var(--bg-2) 100%);
            color: var(--text);
        }

        .stApp::before,
        .stApp::after {
            content: "";
            position: fixed;
            inset: auto;
            width: 22rem;
            height: 22rem;
            border-radius: 999px;
            filter: blur(42px);
            opacity: 0.18;
            pointer-events: none;
            z-index: 0;
            animation: float 14s ease-in-out infinite;
        }

        .stApp::before {
            top: -6rem;
            right: -4rem;
            background: var(--accent-2);
        }

        .stApp::after {
            bottom: -7rem;
            left: -5rem;
            background: var(--accent);
            animation-delay: -7s;
        }

        section.main > div {
            position: relative;
            z-index: 1;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(4, 10, 18, 0.92), rgba(8, 18, 31, 0.88));
            border-right: 1px solid var(--border);
        }

        [data-testid="stSidebar"] * {
            color: var(--text);
        }

        [data-testid="stFileUploaderDropzone"],
        [data-testid="stSlider"],
        [data-testid="stChatInput"] textarea,
        [data-testid="stChatMessage"],
        .glass-card {
            backdrop-filter: blur(16px);
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 22px;
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.24);
        }

        [data-testid="stFileUploaderDropzone"] {
            padding: 1rem 1.1rem;
        }

        [data-testid="stFileUploaderDropzone"]:hover,
        [data-testid="stFileUploaderDropzone"]:focus-within {
            border-color: rgba(87, 209, 255, 0.45);
            transform: translateY(-1px);
        }

        [data-testid="stButton"] button {
            border-radius: 999px !important;
            border: 1px solid transparent !important;
            transition: transform 160ms ease, box-shadow 160ms ease, border-color 160ms ease;
        }

        [data-testid="stButton"] button[kind="primary"] {
            background: linear-gradient(135deg, var(--accent), var(--accent-2));
            color: #05111f;
            box-shadow: 0 16px 32px rgba(87, 209, 255, 0.20);
        }

        [data-testid="stButton"] button:hover {
            transform: translateY(-1px) scale(1.01);
            border-color: rgba(255, 255, 255, 0.18) !important;
        }

        [data-testid="stChatMessage"] {
            padding: 0.9rem 1rem;
            animation: fadeUp 320ms ease both;
        }

        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
            color: var(--text);
        }

        [data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
            background: linear-gradient(135deg, rgba(87, 209, 255, 0.16), rgba(124, 140, 255, 0.14));
            border-color: rgba(87, 209, 255, 0.30);
        }

        [data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) {
            background: linear-gradient(135deg, rgba(12, 26, 42, 0.95), rgba(17, 33, 54, 0.86));
            border-color: rgba(255, 255, 255, 0.08);
        }

        [data-testid="stChatInput"] textarea {
            color: var(--text) !important;
            border-radius: 18px !important;
            padding: 1rem 1.1rem !important;
        }

        .hero-wrap {
            display: grid;
            gap: 1rem;
            grid-template-columns: 1.4fr 0.9fr;
            align-items: stretch;
            margin: 0.5rem 0 1.25rem 0;
        }

        .hero-panel,
        .info-panel {
            background: linear-gradient(180deg, rgba(9, 18, 30, 0.88), rgba(11, 21, 35, 0.74));
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 28px;
            padding: 1.35rem 1.35rem 1.2rem 1.35rem;
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.24);
            position: relative;
            overflow: hidden;
            animation: fadeUp 420ms ease both;
        }

        .hero-panel::after,
        .info-panel::after {
            content: "";
            position: absolute;
            inset: auto -8rem -7rem auto;
            width: 14rem;
            height: 14rem;
            border-radius: 999px;
            background: radial-gradient(circle, rgba(87, 209, 255, 0.22), transparent 68%);
            pointer-events: none;
        }

        .eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.42rem 0.78rem;
            border-radius: 999px;
            border: 1px solid rgba(87, 209, 255, 0.24);
            background: rgba(87, 209, 255, 0.10);
            color: var(--accent);
            font-size: 0.82rem;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }

        .hero-title {
            margin: 0.9rem 0 0.5rem 0;
            font-size: clamp(2.1rem, 4vw, 3.5rem);
            line-height: 1.02;
            font-weight: 800;
            color: var(--text);
        }

        .hero-title span {
            background: linear-gradient(135deg, var(--accent), #d5f4ff 40%, var(--accent-3));
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
        }

        .hero-copy {
            color: var(--muted);
            font-size: 1.02rem;
            line-height: 1.6;
            max-width: 58ch;
        }

        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-top: 1rem;
        }

        .pill {
            padding: 0.45rem 0.72rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.08);
            color: var(--text);
            font-size: 0.85rem;
        }

        .timeline {
            display: grid;
            gap: 0.75rem;
            margin-top: 0.25rem;
        }

        .step {
            display: flex;
            gap: 0.75rem;
            align-items: flex-start;
            padding: 0.85rem 0.9rem;
            border-radius: 18px;
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.07);
        }

        .step-badge {
            flex: 0 0 auto;
            width: 2rem;
            height: 2rem;
            display: grid;
            place-items: center;
            border-radius: 999px;
            background: linear-gradient(135deg, var(--accent), var(--accent-2));
            color: #05111f;
            font-weight: 800;
        }

        .step strong {
            color: var(--text);
        }

        .step p {
            margin: 0.15rem 0 0 0;
            color: var(--muted);
            font-size: 0.92rem;
            line-height: 1.45;
        }

        @keyframes float {
            0%, 100% { transform: translate3d(0, 0, 0) scale(1); }
            50% { transform: translate3d(0, 18px, 0) scale(1.05); }
        }

        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(12px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @media (max-width: 900px) {
            .hero-wrap {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_styles()

st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-panel">
            <div class="eyebrow">Gemini + LangChain + FAISS</div>
            <div class="hero-title">A <span>simple RAG chatbot</span> with a cleaner, animated UI</div>
            <div class="hero-copy">
                Upload a PDF or text file, build a vector index, and ask questions with grounded answers
                pulled from your document.
            </div>
            <div class="pill-row">
                <div class="pill">Retrieval grounded</div>
                <div class="pill">Beginner friendly</div>
                <div class="pill">Streamlit interface</div>
                <div class="pill">Local documents</div>
            </div>
        </div>
        <div class="info-panel">
            <div class="eyebrow">How it works</div>
            <div class="timeline">
                <div class="step"><div class="step-badge">1</div><div><strong>Load</strong><p>Pick a PDF or text file from your machine.</p></div></div>
                <div class="step"><div class="step-badge">2</div><div><strong>Index</strong><p>Split into chunks and store embeddings in FAISS.</p></div></div>
                <div class="step"><div class="step-badge">3</div><div><strong>Chat</strong><p>Ask a question and get a response from Gemini.</p></div></div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.caption("Upload a PDF or text file, then ask questions using retrieval-based answers.")


def save_upload_to_temp_file(uploaded_file) -> str:
    """Store the uploaded file on disk so the document loaders can read it."""

    suffix = Path(uploaded_file.name).suffix or ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.getvalue())
        return temp_file.name


with st.sidebar:
    st.header("Document settings")
    uploaded_file = st.file_uploader("Upload a PDF or text file", type=["pdf", "txt", "md"])
    chunk_size = st.slider("Chunk size", min_value=500, max_value=2000, value=DEFAULT_CHUNK_SIZE, step=100)
    chunk_overlap = st.slider(
        "Chunk overlap",
        min_value=0,
        max_value=500,
        value=DEFAULT_CHUNK_OVERLAP,
        step=50,
    )
    top_k = st.slider("Top-k retrieval chunks", min_value=1, max_value=10, value=DEFAULT_TOP_K, step=1)
    build_button = st.button("Build chatbot", type="primary")


if "chatbot" not in st.session_state:
    st.session_state.chatbot = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


if build_button:
    if uploaded_file is None:
        st.warning("Please upload a PDF or text file first.")
    else:
        with st.spinner("Loading document and building vector store..."):
            temp_path = save_upload_to_temp_file(uploaded_file)
            documents = load_documents(temp_path)
            chunks = split_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            st.session_state.chatbot = RAGChatbot(chunks, top_k=top_k)
            st.session_state.chat_history = []
        st.success("Chatbot is ready. Start asking questions below.")


if st.session_state.chatbot is None:
    st.markdown(
        """
        <div class="glass-card" style="padding: 1rem 1.1rem; margin-top: 0.4rem;">
            Upload a document and click <strong>Build chatbot</strong> to begin.
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    for user_message, assistant_message in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(user_message)
        with st.chat_message("assistant"):
            st.write(assistant_message)

    user_question = st.chat_input("Ask a question about the uploaded document")
    if user_question:
        with st.chat_message("user"):
            st.write(user_question)

        with st.spinner("Thinking..."):
            answer, documents = st.session_state.chatbot.ask(
                user_question,
                st.session_state.chat_history,
            )

        with st.chat_message("assistant"):
            st.write(answer)
            with st.expander("Retrieved context"):
                for index, document in enumerate(documents, start=1):
                    source = document.metadata.get("source", "Unknown source")
                    page = document.metadata.get("page")
                    page_label = f"page {page + 1}" if isinstance(page, int) else "unknown page"
                    st.markdown(f"**Chunk {index}** - {source} ({page_label})")
                    st.write(document.page_content)

        st.session_state.chat_history.append((user_question, answer))
