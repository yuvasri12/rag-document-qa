import streamlit as st
import tempfile
import os
from src.rag_pipeline import load_pdf, split_documents, create_vector_store, get_qa_chain, answer_question

st.set_page_config(
    page_title="Document Q&A — AI Assistant",
    page_icon="🤖",
    layout="centered"
)

st.markdown("""
<style>
    .main { padding-top: 2rem; }
    .stApp { background-color: #f8fafc; }
    .hero-title {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #1e40af, #7c3aed);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .hero-sub {
        color: #64748b;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .answer-box {
        background: white;
        border-left: 4px solid #7c3aed;
        border-radius: 0 12px 12px 0;
        padding: 1.2rem 1.5rem;
        margin-top: 1rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        color: #1e293b;
        font-size: 1rem;
        line-height: 1.7;
    }
    .stat-box {
        background: linear-gradient(135deg, #ede9fe, #dbeafe);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        margin-bottom: 1rem;
    }
    .stat-num {
        font-size: 2rem;
        font-weight: 700;
        color: #4f46e5;
    }
    .stat-label {
        font-size: 0.85rem;
        color: #64748b;
    }
    .tech-badge {
        display: inline-block;
        background: #ede9fe;
        color: #5b21b6;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 500;
        margin: 3px;
    }
    .stTextInput input {
        border-radius: 10px !important;
        border: 2px solid #e2e8f0 !important;
        padding: 0.75rem !important;
        font-size: 1rem !important;
    }
    .stTextInput input:focus {
        border-color: #7c3aed !important;
        box-shadow: 0 0 0 3px rgba(124,58,237,0.1) !important;
    }
    .stButton button {
        background: linear-gradient(135deg, #1e40af, #7c3aed) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.6rem 2rem !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        width: 100% !important;
    }
    .stButton button:hover {
        opacity: 0.9 !important;
        transform: translateY(-1px) !important;
    }
    div[data-testid="stFileUploader"] {
        border: 2px dashed #c4b5fd !important;
        border-radius: 12px !important;
        padding: 1rem !important;
        background: #faf5ff !important;
    }
    .history-item {
        background: white;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        border: 1px solid #e2e8f0;
    }
    .q-label { color: #7c3aed; font-weight: 600; font-size: 0.85rem; }
    .a-label { color: #1e40af; font-weight: 600; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="hero-title">Document Q&A — AI Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Upload any PDF and ask questions in plain English. Powered by RAG + Gemini AI.</div>', unsafe_allow_html=True)

st.markdown("""
<span class="tech-badge">RAG Pipeline</span>
<span class="tech-badge">LangChain</span>
<span class="tech-badge">FAISS Vector DB</span>
<span class="tech-badge">Gemini AI</span>
<span class="tech-badge">Python</span>
""", unsafe_allow_html=True)

st.markdown("---")

# Session state for chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "chunks_count" not in st.session_state:
    st.session_state.chunks_count = 0

# Upload section
st.markdown("### Upload your document")
uploaded_file = st.file_uploader("", type=["pdf"], label_visibility="collapsed")

if uploaded_file is not None:
    if st.session_state.qa_chain is None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        with st.spinner("Reading and indexing your document..."):
            docs = load_pdf(tmp_path)
            chunks = split_documents(docs)
            vector_store = create_vector_store(chunks)
            st.session_state.qa_chain = get_qa_chain(vector_store)
            st.session_state.chunks_count = len(chunks)
            os.unlink(tmp_path)

    # Stats row
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="stat-box"><div class="stat-num">{st.session_state.chunks_count}</div><div class="stat-label">Chunks indexed</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="stat-box"><div class="stat-num">{len(st.session_state.chat_history)}</div><div class="stat-label">Questions asked</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="stat-box"><div class="stat-num">AI</div><div class="stat-label">Gemini powered</div></div>', unsafe_allow_html=True)

    st.success(f"Document ready! Ask anything about it below.")
    st.markdown("---")

    # Question input
    st.markdown("### Ask a question")
    question = st.text_input("", placeholder="e.g. What are the key skills mentioned?", label_visibility="collapsed")

    if st.button("Ask AI"):
        if question.strip():
            with st.spinner("Thinking..."):
                answer = answer_question(st.session_state.qa_chain, question)
                st.session_state.chat_history.append({"q": question, "a": answer})

            st.markdown("#### Answer")
            st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)
        else:
            st.warning("Please type a question first!")

    # Chat history
    if len(st.session_state.chat_history) > 1:
        st.markdown("---")
        st.markdown("### Previous questions")
        for item in reversed(st.session_state.chat_history[:-1]):
            st.markdown(f"""
            <div class="history-item">
                <div class="q-label">Q: {item['q']}</div>
                <div style="color:#475569;margin-top:4px;font-size:0.9rem">{item['a'][:200]}...</div>
            </div>
            """, unsafe_allow_html=True)

else:
    st.session_state.qa_chain = None
    st.session_state.chat_history = []

    # How it works section
    st.markdown("### How it works")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("**1. Upload**\n\nDrop any PDF — resume, report, document")
    with col2:
        st.markdown("**2. Index**\n\nAI splits and embeds the content into vectors")
    with col3:
        st.markdown("**3. Search**\n\nFAISS finds the most relevant chunks instantly")
    with col4:
        st.markdown("**4. Answer**\n\nGemini generates a grounded, accurate answer")

    st.markdown("---")
    st.markdown("**Try it with:**")
    st.markdown("- Your resume PDF → ask 'What are my key skills?'")
    st.markdown("- A job description → ask 'What are the requirements?'")
    st.markdown("- Any document → ask anything about its content")