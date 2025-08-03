import streamlit as st
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from utils.build_graph import build_knowledge_graph
from rank_bm25 import BM25Okapi
import os
import re


def process_documents(uploaded_files, reranker, embed_model_name, base_url):
    # 加载所有文档
    documents = []
    for file in uploaded_files:
        if file.type == "application/pdf":
            loader = PyPDFLoader(file)
        elif file.type == "text/plain":
            loader = TextLoader(file)
        elif file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            loader = Docx2txtLoader(file)
        documents.extend(loader.load())
    
    # 文本切分
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(documents)
    
    # 生成嵌入
    embeddings = OllamaEmbeddings(
        model=embed_model_name,
        base_url=base_url
    )
    
    # 创建向量存储
    vectorstore = FAISS.from_documents(chunks, embeddings)
    
    # 创建检索器管道（返回供后续使用）
    return vectorstore.as_retriever(search_kwargs={"k": 10})