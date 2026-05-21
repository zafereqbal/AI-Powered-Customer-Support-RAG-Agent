import streamlit as st
import os
from rag_engine import RAGEngine

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Support Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

/* Dark sidebar */
[data-testid="stSidebar"] {
    background: #0d0d0d;
    border-right: 1px solid #2a2a2a;
}
[data-testid="stSidebar"] * { color: #e0e0e0 !important; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #ff4b4b !important; }

/* Main background */
.main { background: #f5f5f0; }

/* Ticket card */
.ticket-card {
    background: white;
    border-left: 4px solid #ff4b4b;
    border-radius: 4px;
    padding: 16px 20px;
    margin-bottom: 12px;
    box-shadow: 2px 2px 0px #e0e0e0;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 13px;
}

/* Answer box */
.answer-box {
    background: #0d0d0d;
    color: #00ff88;
    border-radius: 6px;
    padding: 20px 24px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 13px;
    line-height: 1.7;
    margin-top: 12px;
    border: 1px solid #1a1a1a;
}

/* Source chunk */
.source-chunk {
    background: #fff8f0;
    border: 1px solid #ffe0c0;
    border-radius: 4px;
    padding: 10px 14px;
    margin-bottom: 8px;
    font-size: 12px;
    font-family: 'IBM Plex Mono', monospace;
    color: #555;
}

/* Stat boxes */
.stat-box {
    background: white;
    border: 1px solid #e0e0e0;
    border-radius: 6px;
    padding: 14px;
    text-align: center;
    box-shadow: 2px 2px 0 #e0e0e0;
}
.stat-number { font-size: 28px; font-weight: 600; color: #ff4b4b; font-family: 'IBM Plex Mono', monospace; }
.stat-label  { font-size: 11px; color: #888; text-transform: uppercase; letter-spacing: 1px; }

/* Header strip */
.header-strip {
    background: #0d0d0d;
    color: white;
    padding: 18px 28px;
    border-radius: 8px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    gap: 12px;
}
.header-strip h1 { margin: 0; font-size: 22px; font-family: 'IBM Plex Mono', monospace; color: white; }
.header-strip p  { margin: 0; font-size: 13px; color: #888; }

/* Badge */
.badge {
    display: inline-block;
    background: #ff4b4b;
    color: white;
    font-size: 10px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 20px;
    letter-spacing: 0.5px;
    margin-left: 8px;
    vertical-align: middle;
}

/* Stremlit input overrides */
.stTextArea textarea {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 13px;
    border: 1px solid #ddd;
    border-radius: 4px;
}
.stButton button {
    background: #ff4b4b !important;
    color: white !important;
    border: none !important;
    border-radius: 4px !important;
    font-weight: 600 !important;
    letter-spacing: 0.5px !important;
}
.stButton button:hover {
    background: #cc3333 !important;
}
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
if "rag" not in st.session_state:
    st.session_state.rag = None
if "history" not in st.session_state:
    st.session_state.history = []
if "doc_count" not in st.session_state:
    st.session_state.doc_count = 0

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    ollama_model = st.selectbox(
        "Ollama Model",
        ["llama3.2", "llama3.1", "llama3", "mistral", "gemma2", "phi3", "qwen2.5"],
        index=0,
        help="Make sure the model is pulled: `ollama pull llama3.2`",
    )

    st.info("🟢 Free & local — no API key needed!", icon="💡")

    st.markdown("---")
    st.markdown("### 📚 Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload support documents",
        type=["txt", "pdf", "md"],
        accept_multiple_files=True,
        help="Upload .txt, .md, or .pdf files as your support knowledge base",
    )

    sample_docs = st.checkbox("Load sample support docs", value=True,
                               help="Pre-loads example FAQ/knowledge base entries")

    col1, col2 = st.columns(2)
    with col1:
        chunk_size = st.slider("Chunk size", 200, 1000, 500, 50)
    with col2:
        top_k = st.slider("Top-K chunks", 1, 8, 3)

    if st.button("🚀 Initialize / Reload Agent", use_container_width=True):
        with st.spinner("Building vector store…"):
            try:
                rag = RAGEngine(model=ollama_model, chunk_size=chunk_size, top_k=top_k)

                docs = []
                if sample_docs:
                    docs += rag.get_sample_documents()

                if uploaded_files:
                    for f in uploaded_files:
                        text = f.read().decode("utf-8", errors="ignore")
                        docs.append({"source": f.name, "content": text})

                if not docs:
                    st.warning("No documents loaded. Add files or enable sample docs.")
                else:
                    count = rag.ingest_documents(docs)
                    st.session_state.rag = rag
                    st.session_state.doc_count = count
                    st.session_state.history = []
                    st.success(f"✅ {count} chunks indexed!")
            except Exception as e:
                st.error(f"Error: {e}")

    st.markdown("---")
    st.markdown("### 📊 Stats")
    st.markdown(f"""
    <div class='stat-box'>
        <div class='stat-number'>{st.session_state.doc_count}</div>
        <div class='stat-label'>Chunks Indexed</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown(f"""
    <div class='stat-box' style='margin-top:10px'>
        <div class='stat-number'>{len(st.session_state.history)}</div>
        <div class='stat-label'>Tickets Resolved</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.caption("Powered by Ollama (local) + ChromaDB + LangChain")

# ── Main area ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class='header-strip'>
    <div>
        <h1>🤖 AI Customer Support Agent <span class='badge'>RAG</span></h1>
        <p>Retrieval-Augmented Generation · Ollama (Free Local LLM) · ChromaDB · Streamlit</p>
    </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["💬 Support Desk", "📜 Ticket History"])

# ── Tab 1: Support desk ───────────────────────────────────────────────────────
with tab1:
    if st.session_state.rag is None:
        st.info("👈 Choose the Ollama Model, then click **Initialize Agent** in the sidebar to get started.")
    else:
        st.markdown("#### 🎫 Submit a Support Ticket")
        query = st.text_area("Describe your issue…", height=120,
                              placeholder="e.g. How do I reset my password? / My order hasn't arrived / I can't log into my account")

        col_a, col_b = st.columns([1, 5])
        with col_a:
            submit = st.button("Submit Ticket", use_container_width=True)
        with col_b:
            if st.button("🗑️ Clear History"):
                st.session_state.history = []
                st.rerun()

        if submit and query.strip():
            with st.spinner("🔍 Searching knowledge base & generating response…"):
                try:
                    result = st.session_state.rag.query(query)
                    st.session_state.history.insert(0, {
                        "ticket": query,
                        "answer": result["answer"],
                        "sources": result["sources"],
                    })
                except Exception as e:
                    st.error(f"Error: {e}")

        # Show latest result
        if st.session_state.history:
            latest = st.session_state.history[0]
            st.markdown("---")
            st.markdown("#### 🧾 Latest Response")
            st.markdown(f"<div class='ticket-card'><b>Ticket:</b> {latest['ticket']}</div>",
                        unsafe_allow_html=True)
            st.markdown(f"<div class='answer-box'>{latest['answer'].replace(chr(10), '<br>')}</div>",
                        unsafe_allow_html=True)

            with st.expander("📎 Retrieved source chunks"):
                for i, src in enumerate(latest["sources"], 1):
                    st.markdown(f"""
                    <div class='source-chunk'>
                        <b>[{i}] {src['source']}</b><br><br>{src['text'][:400]}{'…' if len(src['text']) > 400 else ''}
                    </div>
                    """, unsafe_allow_html=True)

# ── Tab 2: History ────────────────────────────────────────────────────────────
with tab2:
    if not st.session_state.history:
        st.info("No tickets yet. Submit a question on the Support Desk tab.")
    else:
        for i, item in enumerate(st.session_state.history):
            with st.expander(f"🎫 Ticket #{len(st.session_state.history) - i}  —  {item['ticket'][:80]}"):
                st.markdown(f"<div class='ticket-card'>{item['ticket']}</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='answer-box'>{item['answer'].replace(chr(10), '<br>')}</div>",
                            unsafe_allow_html=True)
                st.caption(f"Sources: {', '.join(s['source'] for s in item['sources'])}")
