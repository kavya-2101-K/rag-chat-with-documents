
import streamlit as st
import os
from io import BytesIO
from pypdf import PdfReader
from google import genai
from google.genai import types
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

st.set_page_config(page_title="Chat With Your Documents", page_icon="📄")

st.title("📄 Chat With Your Documents")
st.write("Upload a PDF and ask questions about it!")

try:
    API_KEY = st.secrets["GOOGLE_API_KEY"]
except Exception:
    API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    st.error("Please configure your GOOGLE_API_KEY in Secrets.")
    st.stop()

client = genai.Client(api_key=API_KEY)

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file:
    file_bytes = uploaded_file.getvalue()

    if st.session_state.get("file_name") != uploaded_file.name:
        reader = PdfReader(BytesIO(file_bytes))
        text = ""

        for page in reader.pages:
            text += page.extract_text() or ""

        if not text.strip():
            st.error("No readable text found in this PDF.")
            st.stop()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

        chunks = splitter.split_text(text)
        embeddings = model.encode(chunks)

        if "db" not in st.session_state:
            st.session_state.db = chromadb.Client()

        try:
            st.session_state.db.delete_collection("documents")
        except Exception:
            pass

        collection = st.session_state.db.create_collection("documents")

        collection.add(
            documents=chunks,
            embeddings=embeddings.tolist(),
            ids=[str(i) for i in range(len(chunks))]
        )

        st.session_state.collection = collection
        st.session_state.file_name = uploaded_file.name

    st.success("PDF processed successfully!")

    question = st.text_input("Ask a question about your document")

    if question:
        query_embedding = model.encode([question])[0]

        results = st.session_state.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=3
        )

        context = "\n".join(results["documents"][0])

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=f"""
            Answer using only the context below.
            If the answer is not available, say so.

            Context:
            {context}

            Question:
            {question}
            """
        )

        st.subheader("🤖 AI Answer")
        st.write(response.text)
