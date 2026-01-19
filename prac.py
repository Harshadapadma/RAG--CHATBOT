import streamlit as st
import os
from dotenv import load_dotenv
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage


load_dotenv()
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

if not DEEPSEEK_API_KEY:
    st.error("DEEPSEEK_API_KEY missing")
    st.stop()

st.set_page_config(page_title="PDF Chatbot", layout="wide")
st.title("PDF Chatbot")


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vectordb" not in st.session_state:
    st.session_state.vectordb = None


CHROMA_DIR = "./chroma_db"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

def load_vectordb():
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )

def process_pdfs(uploaded_files: List):
    all_docs = []

    for pdf in uploaded_files:
        temp_path = f"temp_{pdf.name}"
        with open(temp_path, "wb") as f:
            f.write(pdf.read())

        loader = PyPDFLoader(temp_path)
        all_docs.extend(loader.load())
        os.remove(temp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    return splitter.split_documents(all_docs)


uploaded_pdfs = st.file_uploader(
    "Upload one or more PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_pdfs and st.button("Process PDFs"):
    with st.spinner("Processing PDFs..."):
        chunks = process_pdfs(uploaded_pdfs)

        vectordb = load_vectordb()
        vectordb.add_documents(chunks)
        vectordb.persist()

        st.session_state.vectordb = vectordb

    st.success("PDFs indexed successfully!")

if st.session_state.vectordb is None and os.path.exists(CHROMA_DIR):
    st.session_state.vectordb = load_vectordb()

st.divider()
st.subheader("Chat")

for msg in st.session_state.chat_history:
    if isinstance(msg, HumanMessage):
        st.chat_message("user").write(msg.content)
    else:
        st.chat_message("assistant").write(msg.content)

llm = ChatOpenAI(
    model="deepseek-chat",
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com/v1",
    temperature=0,
    streaming=True
)


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant.\n"
        "Answer ONLY using the context below.\n"
        "If the answer is not present, say 'I don't know'.\n\n"
        "Context:\n{context}"
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

query = st.chat_input("Ask a question from the PDFs...")

if query:
    if not st.session_state.vectordb:
        st.warning("Please upload and process PDFs first.")
        st.stop()

    retriever = st.session_state.vectordb.as_retriever(search_kwargs={"k": 4})

    docs = retriever.invoke(query)
    context = "\n\n".join(d.page_content for d in docs)

    chain = (
        prompt
        | llm
        | StrOutputParser()
    )

    st.session_state.chat_history.append(HumanMessage(content=query))
    st.chat_message("user").write(query)

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""

        for token in chain.stream({
            "context": context,
            "question": query,
            "chat_history": st.session_state.chat_history
        }):
            full_response += token
            response_placeholder.markdown(full_response)

    st.session_state.chat_history.append(
        AIMessage(content=full_response)
    )
