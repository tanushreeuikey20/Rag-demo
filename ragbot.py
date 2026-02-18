import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama

st.set_page_config(page_title="C++ RAG ChatBot", layout="wide")
st.title("💭 C++ RAG ChatBot using Ollama")

# Load environment variables
load_dotenv()

@st.cache_resource
def load_vectorstore():
    
    loader = TextLoader("C++_Introduction.txt", encoding="utf-8")
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )
    final_docs = text_splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.from_documents(final_docs, embeddings)
    return db

db = load_vectorstore()

# Load Ollama model
llm = Ollama(model="gemma2:2b")

user_question = st.text_input("Ask the question about C++:")

if user_question:
    with st.spinner("Thinking..."):
        docs = db.similarity_search(user_question)

        context = "\n".join([doc.page_content for doc in docs])

        prompt = f"""
Answer the question using only the context below.

Context:
{context}

Question:
{user_question}

Answer:
"""

        response = llm.invoke(prompt)

        st.subheader("Answer:")
        st.write(response)
