import streamlit as st
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

if not DEEPSEEK_API_KEY:
    st.error("DEEPSEEK_API_KEY missing")
    st.stop()

st.set_page_config(page_title="RAG", layout="wide")
st.title(" RAG ")


@st.cache_resource
def load_vectorstore(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma.from_documents(chunks, embeddings)
    return vectordb

uploaded_pdf = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded_pdf:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_pdf.read())

    st.success("PDF uploaded")

    vectordb = load_vectorstore("temp.pdf")
    retriever = vectordb.as_retriever(search_kwargs={"k": 4})

    llm = ChatOpenAI(
        model="deepseek-chat",
        api_key=DEEPSEEK_API_KEY,
        base_url="https://api.deepseek.com/v1",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant.
Answer ONLY from the context below.
If the answer is not present, say "I don't know".

Context:
{context}

Question:
{question}
""")

    chain = (
        {"context": retriever | (lambda d: "\n\n".join(x.page_content for x in d)),
         "question": lambda x: x}
        | prompt
        | llm
        | StrOutputParser()
    )

    query = st.text_input("Ask a question")

    if st.button("Ask") and query:
        with st.spinner("Thinking..."):
            answer = chain.invoke(query)

        st.subheader("Answer")
        st.write(answer)

else:
    st.info("Upload a PDF to begin.")
