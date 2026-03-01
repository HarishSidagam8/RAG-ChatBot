"""
RAG Chatbot with Groq + Astra DB
=================================
A complete Retrieval-Augmented Generation application using:
- Groq API (Llama3) for LLM inference
- Astra DB (DataStax) as vector store
- LangChain as the orchestration framework
- HuggingFace sentence-transformers for embeddings
- Streamlit for the user interface
"""

import os
import tempfile

# ── Force PyTorch backend BEFORE any HuggingFace / transformers import ──────
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import streamlit as st
from dotenv import load_dotenv

# LangChain imports — all using correct 0.2+ module paths
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Cassandra
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Astra DB / Cassio
import cassio

# ──────────────────────────────────────────────
# 1. Load environment variables
# ──────────────────────────────────────────────
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
ASTRA_DB_APPLICATION_TOKEN = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
ASTRA_DB_ID = os.getenv("ASTRA_DB_ID")

# ──────────────────────────────────────────────
# 2. Streamlit page configuration
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Chatbot with Groq + Astra DB",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 RAG Chatbot with Groq + Astra DB")
st.markdown("Upload PDF documents, then ask questions grounded in their content.")

# ──────────────────────────────────────────────
# 3. Validate API keys on startup
# ──────────────────────────────────────────────
def validate_env_vars() -> bool:
    """Check that all required environment variables are present."""
    missing = []
    if not GROQ_API_KEY:
        missing.append("GROQ_API_KEY")
    if not ASTRA_DB_APPLICATION_TOKEN:
        missing.append("ASTRA_DB_APPLICATION_TOKEN")
    if not ASTRA_DB_ID:
        missing.append("ASTRA_DB_ID")

    if missing:
        st.error(
            f"❌ Missing required environment variables: {', '.join(missing)}\n\n"
            "Please add them to your `.env` file and restart the app."
        )
        return False
    return True

# ──────────────────────────────────────────────
# 4. Session state initialisation
# ──────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vector_store_ready" not in st.session_state:
    st.session_state.vector_store_ready = False

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# ──────────────────────────────────────────────
# 5. Helper: initialise Astra DB connection
# ──────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def init_astra_db():
    """Initialise Cassio connection to Astra DB (cached across reruns)."""
    cassio.init(
        token=ASTRA_DB_APPLICATION_TOKEN,
        database_id=ASTRA_DB_ID,
    )

# ──────────────────────────────────────────────
# 6. Helper: load embeddings model (cached)
# ──────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_embeddings():
    """Load HuggingFace sentence-transformers embeddings (free, local, PyTorch-only)."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

# ──────────────────────────────────────────────
# 7. Helper: load Groq LLM (cached)
# ──────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_llm():
    """Initialise ChatGroq with Llama3."""
    return ChatGroq(
        groq_api_key=GROQ_API_KEY,
	model_name="llama-3.3-70b-versatile",

        temperature=0.2,
    )

# ──────────────────────────────────────────────
# 8. Core: process uploaded PDFs → vector store
# ──────────────────────────────────────────────
def process_pdfs(uploaded_files) -> Cassandra:
    """
    Pipeline:
      PDF files → text extraction → chunking → embeddings → Astra DB
    Returns the populated Cassandra vector store.
    """
    all_docs = []

    # Step 8a: Extract text from each PDF
    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        all_docs.extend(docs)
        os.unlink(tmp_path)  # clean up temp file

    st.info(f"📄 Loaded {len(all_docs)} page(s) from {len(uploaded_files)} PDF(s).")

    # Step 8b: Split text into manageable chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(all_docs)
    st.info(f"✂️  Split into {len(chunks)} chunks.")

    # Step 8c: Load embeddings model
    embeddings = load_embeddings()

    # Step 8d: Store chunks + embeddings in Astra DB
    vector_store = Cassandra.from_documents(
        documents=chunks,
        embedding=embeddings,
        table_name="rag_chatbot_docs",
        session=None,
        keyspace=None,
    )

    return vector_store

# ──────────────────────────────────────────────
# 9. Core: build RAG chain using LCEL
#    (replaces the deprecated RetrievalQA)
# ──────────────────────────────────────────────
def build_qa_chain(vector_store: Cassandra):
    """
    Build a RAG chain using LangChain Expression Language (LCEL):
      question → retriever → format context → prompt → LLM → string output

    LCEL is the modern replacement for the deprecated RetrievalQA class.
    """
    llm = load_llm()

    # Prompt that grounds the answer strictly in retrieved context
    prompt = PromptTemplate.from_template("""You are a helpful assistant. Use ONLY the context below to answer the question.
If the answer is not found in the context, say "I don't have enough information to answer that based on the uploaded documents."

Context:
{context}

Question: {question}

Answer:""")

    # Retriever: fetch top-4 most similar chunks from Astra DB
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )

    def format_docs(docs):
        """Concatenate retrieved document chunks into a single context string."""
        return "\n\n".join(doc.page_content for doc in docs)

    # LCEL chain: input dict → retrieve & format → prompt → LLM → parse string
    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain

# ──────────────────────────────────────────────
# 10. Main application layout
# ──────────────────────────────────────────────
def main():
    if not validate_env_vars():
        st.stop()

    # Initialise Astra DB connection
    try:
        init_astra_db()
    except Exception as e:
        st.error(f"❌ Failed to connect to Astra DB: {e}")
        st.stop()

    # ── Sidebar: document upload & processing ──
    with st.sidebar:
        st.header("📁 Document Upload")
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help="You can upload one or more PDF documents.",
        )

        process_btn = st.button(
            "⚙️ Process Documents",
            disabled=(not uploaded_files),
            use_container_width=True,
        )

        if process_btn and uploaded_files:
            with st.spinner("Processing documents… this may take a moment."):
                try:
                    vector_store = process_pdfs(uploaded_files)
                    st.session_state.vector_store = vector_store
                    st.session_state.vector_store_ready = True
                    st.success("✅ Documents processed and stored in Astra DB!")
                except Exception as e:
                    st.error(f"❌ Error processing documents: {e}")

        # Status indicator
        if st.session_state.vector_store_ready:
            st.success("🟢 Vector store ready – ask your questions!")
        else:
            st.warning("🟡 Upload and process documents to enable the chatbot.")

        st.divider()

        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    # ── Main area: chat interface ──
    st.subheader("💬 Chat")

    # Render existing chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Accept new user input
    user_question = st.chat_input(
        "Ask a question about your documents…",
        disabled=(not st.session_state.vector_store_ready),
    )

    if user_question:
        # Display user message immediately
        with st.chat_message("user"):
            st.markdown(user_question)
        st.session_state.chat_history.append({"role": "user", "content": user_question})

        # Generate and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    chain = build_qa_chain(st.session_state.vector_store)
                    # LCEL chains accept the question string directly
                    answer = chain.invoke(user_question)
                except Exception as e:
                    answer = f"❌ Error generating response: {e}"

                st.markdown(answer)

        st.session_state.chat_history.append({"role": "assistant", "content": answer})

# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    main()
