import os
import tempfile
import re
from datetime import datetime

# ------------------ LOAD ENV ------------------
from dotenv import load_dotenv
load_dotenv()

# Optional but recommended (removes warning)
os.environ["USER_AGENT"] = "deepseek-rag-agent/1.0"

# ------------------ STREAMLIT ------------------
import streamlit as st

# ------------------ LANGCHAIN ------------------
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader

# ------------------ AGNO ------------------
from agno.agent import Agent
from agno.models.ollama import Ollama
from agno.models.google import Gemini
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.vectordb.chroma import ChromaDb

# ------------------ ENV ------------------
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# ------------------ CONSTANTS ------------------
COLLECTION_NAME = "deepseek_rag"
EMBEDDING_MODEL = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001"
)

# ------------------ STREAMLIT INIT ------------------
st.set_page_config(page_title="DeepSeek RAG Agent", layout="wide")
st.title("🐋 DeepSeek Local RAG Reasoning Agent")

# ------------------ SESSION STATE ------------------
session_defaults = {
    "chroma_path": "./chroma_db",
    "model_version": "deepseek-r1:1.5b",
    "processed_documents": [],
    "history": [],
    "use_web_search": False,
    "force_web_search": False,
    "rag_enabled": True,
}

for k, v in session_defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ------------------ SIDEBAR ------------------
st.sidebar.header("🤖 Agent Configuration")
st.session_state.model_version = st.sidebar.radio(
    "Select Model",
    ["deepseek-r1:1.5b"]
)

st.sidebar.header("🔍 RAG Settings")
st.session_state.rag_enabled = st.sidebar.toggle(
    "Enable RAG", value=st.session_state.rag_enabled
)

st.sidebar.header("🌐 Web Search")
st.session_state.use_web_search = st.sidebar.checkbox(
    "Enable Web Search", value=st.session_state.use_web_search
)

if st.sidebar.button("🗑️ Clear Chat"):
    st.session_state.history = []
    st.rerun()

# ------------------ INIT CHROMA ------------------
def init_chroma():
    chroma = ChromaDb(
        collection=COLLECTION_NAME,
        path=st.session_state.chroma_path,
        embedder=EMBEDDING_MODEL,
        persistent_client=True,
    )

    try:
        chroma.client.get_collection(COLLECTION_NAME)
    except Exception:
        chroma.create()

    return chroma

# ------------------ TEXT SPLITTER ------------------
def split_texts(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(documents)

    # IMPORTANT: Do NOT recreate Document objects
    return [c for c in chunks if c.page_content.strip()]

# ------------------ PDF PROCESS ------------------
def process_pdf(uploaded_file):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            loader = PyPDFLoader(tmp.name)
            docs = loader.load()

        for d in docs:
            d.metadata.update({
                "source": uploaded_file.name,
                "type": "pdf",
                "timestamp": datetime.now().isoformat()
            })

        return split_texts(docs)

    except Exception as e:
        st.error(f"PDF Error: {e}")
        return []

# ------------------ WEB PROCESS ------------------
def process_web(url):
    try:
        loader = WebBaseLoader(url)
        docs = loader.load()

        for d in docs:
            d.metadata.update({
                "source": url,
                "type": "web",
                "timestamp": datetime.now().isoformat()
            })

        return split_texts(docs)

    except Exception as e:
        st.error(f"Web Error: {e}")
        return []

# ------------------ RETRIEVAL ------------------
def retrieve_documents(prompt, chroma_client):
    collection = chroma_client.client.get_collection(COLLECTION_NAME)
    results = collection.query(
        query_texts=[prompt],
        n_results=5
    )
    docs = results.get("documents", [])
    return docs, len(docs) > 0

# ------------------ AGENTS ------------------
def get_web_search_agent():
    return Agent(
        name="Web Search Agent",
        model=Gemini(id="gemini-2.0-flash-exp"),
        tools=[DuckDuckGoTools()],
        instructions="Search the web and summarize key points.",
        markdown=True,
    )

def get_rag_agent():
    return Agent(
        name="DeepSeek RAG Agent",
        model=Ollama(id=st.session_state.model_version),
        instructions="Answer strictly using the provided context.",
        markdown=True,
    )

def filter_think_tags(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

# ------------------ CHAT UI ------------------
chat_col, toggle_col = st.columns([0.9, 0.1])

with chat_col:
    prompt = st.chat_input(
        "Ask your question..."
        if st.session_state.rag_enabled
        else "Ask me anything..."
    )

with toggle_col:
    st.session_state.force_web_search = st.toggle("🌐")

# ------------------ FILE UPLOAD ------------------
if st.session_state.rag_enabled:
    chroma_client = init_chroma()

    st.sidebar.header("📁 Data Upload")
    uploaded_file = st.sidebar.file_uploader("Upload PDF", type=["pdf"])
    web_url = st.sidebar.text_input("Enter URL")

    if uploaded_file and uploaded_file.name not in st.session_state.processed_documents:
        docs = process_pdf(uploaded_file)
        if docs:
            collection = chroma_client.client.get_collection(COLLECTION_NAME)
            collection.add(
                ids=[str(i) for i in range(len(docs))],
                documents=[d.page_content for d in docs],
                metadatas=[d.metadata for d in docs]
            )
            st.session_state.processed_documents.append(uploaded_file.name)

    if web_url and web_url not in st.session_state.processed_documents:
        docs = process_web(web_url)
        if docs:
            collection = chroma_client.client.get_collection(COLLECTION_NAME)
            collection.add(
                ids=[str(i) for i in range(len(docs))],
                documents=[d.page_content for d in docs],
                metadatas=[d.metadata for d in docs]
            )
            st.session_state.processed_documents.append(web_url)

# ------------------ QUERY HANDLING ------------------
if prompt:
    with st.chat_message("user"):
        st.write(prompt)

    context = ""

    if st.session_state.rag_enabled and not st.session_state.force_web_search:
        docs, found = retrieve_documents(prompt, chroma_client)
        if found:
            context = "\n\n".join([p for doc in docs for p in doc])

    if (not context or st.session_state.force_web_search) and st.session_state.use_web_search:
        with st.spinner("🔍 Searching web..."):
            web_agent = get_web_search_agent()
            context = web_agent.run(prompt).content

    with st.spinner("🤖 Generating response..."):
        rag_agent = get_rag_agent()
        response = rag_agent.run(
            f"Context:\n{context}\n\nQuestion:\n{prompt}"
        ).content

    with st.chat_message("assistant"):
        st.write(filter_think_tags(response))

else:
    st.info("Ask a question to start 🚀")
