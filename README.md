# 🤖 AI Document Q&A System (RAG-based)

### Overview
This is a sophisticated Retrieval-Augmented Generation (RAG) system that allows users to chat with multiple PDF documents using the **Grok-1 API** and **FAISS** vector database.

### Core Technologies
- **LLM:** Groq (Llama-3.3-70b)
- **Framework:** LangChain
- **Embeddings:** HuggingFace (all-MiniLM-L6-v2)
- **Vector Store:** FAISS
- **UI:** Streamlit

### How to Run
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Add your Groq API Key in `app.py`.
4. Run the app: `streamlit run app.py`