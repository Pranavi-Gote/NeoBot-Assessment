import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.tools import DuckDuckGoSearchRun
from models.embeddings import get_embedding_model

def get_pdf_text(pdf_docs):
    # 1. Read the PDFs
    documents = []
    for pdf in pdf_docs:
        # We have to save the file briefly to read it
        with open(f"temp_{pdf.name}", "wb") as f:
            f.write(pdf.getbuffer())
        
        loader = PyPDFLoader(f"temp_{pdf.name}")
        documents.extend(loader.load())
        
        # Delete the temp file to keep things clean
        os.remove(f"temp_{pdf.name}")
    
    # 2. Chop the text into small pieces
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(documents)
    
    # 3. Turn pieces into numbers (Embeddings) and store them
    embeddings = get_embedding_model()
    vectorstore = FAISS.from_documents(splits, embeddings)
    
    return vectorstore

def perform_web_search(query):
    # This searches DuckDuckGo for live info
    search = DuckDuckGoSearchRun()
    try:
        results = search.run(query)
        return results
    except Exception as e:
        return f"Search failed: {e}"