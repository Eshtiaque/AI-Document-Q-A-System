import streamlit as st
import os
import speech_recognition as sr
from PyPDF2 import PdfReader
import docx2txt
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA
import dotenv
from dotenv import load_dotenv

# .env ফাইল থেকে ভেরিয়েবল লোড করবে
load_dotenv()

print("Available microphones:", sr.Microphone.list_microphone_names())


# -----------------------------
# 1. Page config
# -----------------------------
st.set_page_config(
    page_title="Industrial AI Pro",
    page_icon="🤖",
    layout="wide"
)

# -----------------------------
# 2. CSS (chat design fixed)
# -----------------------------
st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at top left, #202635 0, #05070c 55%);
    color: #ffffff;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}

/* Hide Streamlit extras */
header[data-testid="stHeader"] {background: transparent;}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #141624 0%, #05070c 80%);
    border-right: 1px solid #242737;
}

/* Titles */
.section-title {
    font-size: 0.9rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #9ca3af;
    margin-bottom: 0.4rem;
}

.glass-card {
    background: rgba(17, 24, 39, 0.85);
    border-radius: 16px;
    border: 1px solid rgba(148, 163, 184, 0.25);
    box-shadow: 0 18px 45px rgba(15, 23, 42, 0.65);
    padding: 1.2rem 1.4rem;
}

.app-title {
    font-size: 2.1rem;
    font-weight: 700;
    text-align: center;
    background: linear-gradient(90deg, #60a5fa, #a855f7, #f97316);
    -webkit-background-clip: text;
    color: transparent;
    margin-bottom: 0.2rem;
}

.app-subtitle {
    text-align: center;
    color: #9ca3af;
    font-size: 0.9rem;
    margin-bottom: 1.4rem;
}

/* Buttons */
.stButton > button {
    width: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #2563eb, #4f46e5);
    color: white;
    border: 0;
    padding: 0.5rem 0.9rem;
    font-weight: 500;
    font-size: 0.9rem;
    transition: all 0.18s ease-out;
}
.stButton > button:hover {
    filter: brightness(1.12);
    box-shadow: 0 10px 28px rgba(37, 99, 235, 0.45);
    transform: translateY(-1px);
}

/* Chat bubbles */
.chat-bubble-user, .chat-bubble-assistant {
    border-radius: 16px;
    border: 1px solid #4b5563;
    padding: 1rem 1.2rem;
    margin: 0;
    white-space: normal !important;
    word-wrap: break-word;
    line-height: 1.5;
    font-size: 0.95rem;
    max-width: 100%;
    box-sizing: border-box;
}

.chat-bubble-user {
    background: #111827;
}

.chat-bubble-assistant {
    background: #020617;
    border-color: #334155;
}

/* ✅ Chat message wrapper  */
[data-testid="stChatMessage"] {
    width: 100%;
    padding: 0.5rem 0;
    background: transparent !important;
    box-shadow: none !important;
    border-radius: 0 !important;
}

[data-testid="stChatMessage"] > div {
    background: transparent !important;
    padding: 0 !important;
    margin: 0 !important;
}

[data-testid="stChatMessageContent"] {
    background: transparent !important;
}

/* Chat input bar */
div[data-testid="stChatInput"] {
    border-top: 1px solid #111827;
    background: linear-gradient(180deg, rgba(15,23,42,0.2), #020617);
    backdrop-filter: blur(14px);
}

/* System messages */
.stSuccess, .stWarning, .stError, .stInfo {
    border-radius: 12px;
    padding: 0.8rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# 3. GROQ API KEY (from .env)
# -----------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found in environment (.env).")
    st.stop()


# -----------------------------
# 4. State
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# -----------------------------
# 5. File processing
# -----------------------------
def get_text_from_files(files):
    text = ""
    for file in files:
        if file.name.lower().endswith(".pdf"):
            pdf_reader = PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() or ""
        elif file.name.lower().endswith(".docx"):
            text += docx2txt.process(file)
    return text

# -----------------------------
# 6. Sidebar
# -----------------------------
with st.sidebar:
    st.markdown("<div class='section-title'>Workspace</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='glass-card'>"
        "<strong>Industrial AI Pro</strong><br>"
        "<span style='font-size:12px;color:#9ca3af;'>Smart assistant for manuals & safety logs</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<br><div class='section-title'>Knowledge base</div>", unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Upload PDFs / DOCX", type=["pdf", "docx"], accept_multiple_files=True
    )

    col_sb1, col_sb2 = st.columns(2)
    with col_sb1:
        sync_clicked = st.button("✨ Sync KB")
    with col_sb2:
        clear_vec = st.button("🧹 Reset KB")

    if sync_clicked:
        if uploaded_files:
            with st.spinner("Indexing documents..."):
                raw_text = get_text_from_files(uploaded_files)
                splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                chunks = splitter.split_text(raw_text)
                embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
                st.session_state.vector_store = FAISS.from_texts(chunks, embedding=embeddings)
            st.success("✅ Knowledge base synced!")
        else:
            st.error("Please upload documents")

    if clear_vec:
        st.session_state.vector_store = None
        st.success("🧹 KB cleared")

    st.markdown("<br><div class='section-title'>Session</div>", unsafe_allow_html=True)
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# -----------------------------
# 7. Header
# -----------------------------
st.markdown("<div class='app-title'>🏭 Smart Manufacturing AI</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='app-subtitle'>RAG-powered assistant · Groq Llama 3.3</div>",
    unsafe_allow_html=True
)

# -----------------------------
# 8. Chat history
# -----------------------------
for message in st.session_state.messages:
    role = message["role"]
    content = message["content"]
    avatar = "👷" if role == "user" else "🤖"

    with st.chat_message(role, avatar=avatar):
        st.markdown(
            f"<div class='chat-bubble-{ 'user' if role == 'user' else 'assistant' }'>{content}</div>",
            unsafe_allow_html=True,
        )

# -----------------------------
# 9. Voice input
# -----------------------------
def record_voice():
    r = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            r.adjust_for_ambient_noise(source, duration=0.5)
            r.energy_threshold = 300

            with st.spinner("🎙️ Listening... Speak clearly (3-5 sec)"):
                audio = r.listen(source, timeout=10, phrase_time_limit=7)

            try:
                text = r.recognize_google(audio, language="en-IN")
            except:
                text = r.recognize_google(audio, language="bn-BD")

            st.success(f"Voice OK: {text[:50]}...", icon="✅")
            return text

    except sr.UnknownValueError:
        st.warning("Audio unclear. Speak closer, reduce noise.", icon="🔊")
        return None
    except sr.RequestError as e:
        st.error(f"Google API error: {e}", icon="🌐")
        return None
    except Exception as e:
        st.error(f"Mic error: {e}", icon="⚠️")
        return None

# -----------------------------
# 10. Input section
# -----------------------------
col_text, col_voice = st.columns([0.9, 0.1])
with col_voice:
    st.markdown("<span style='font-size:11px;color:#9ca3af;'>Voice</span>", unsafe_allow_html=True)
    voice_btn = st.button("🎙️", help="Speak your question", use_container_width=True)

user_input = st.chat_input("Ask about manuals, alarms, fault codes...")

if voice_btn:
    voice_text = record_voice()
    if voice_text:
        user_input = voice_text

# -----------------------------
# 11. LLM + RAG
# -----------------------------
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user", avatar="👷"):
        st.markdown(f"<div class='chat-bubble-user'>{user_input}</div>", unsafe_allow_html=True)

    if st.session_state.vector_store:
        llm = ChatGroq(
            model_name="llama-3.3-70b-versatile",
            temperature=0.1,
            groq_api_key=GROQ_API_KEY,
        )

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=st.session_state.vector_store.as_retriever()
        )

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("🔍 Analyzing documents..."):
                response = qa_chain.invoke({"query": user_input})
                ans = response["result"]
                st.markdown(f"<div class='chat-bubble-assistant'>{ans}</div>", unsafe_allow_html=True)
                st.session_state.messages.append({"role": "assistant", "content": ans})
    else:
        with st.chat_message("assistant", avatar="🤖"):
            st.info("💡 Upload documents → Sync KB → Ask questions", icon="📚")
