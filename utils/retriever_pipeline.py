import streamlit as st
from utils.build_graph import retrieve_from_graph
from langchain_core.documents import Document
import requests

# 🚀 Query Expansion with HyDE
def expand_query(query,uri,model):
    try:
        response = requests.post(uri, json={
            "model": model,
            "prompt": f"Generate a hypothetical answer to: {query}",
            "stream": False
        }).json()
        return f"{query}\n{response.get('response', '')}"
    except Exception as e:
        st.error(f"Query expansion failed: {str(e)}")
        return query


# 🚀 Advanced Retrieval Pipeline
def retrieve_documents(
    query: str,
    api_url: str,
    model: str,
    chat_history: str,
    retrieval_pipeline,
    reranker=None,
    enable_hyde: bool = True,
    enable_reranking: bool = True,
    max_contexts: int = 3
):
    # 1. 检索初始文档
    base_results = retrieval_pipeline.similarity_search(query, k=max_contexts*2)
    
    # 2. 应用HyDE扩展查询
    if enable_hyde:
        hyde_query = _generate_hyde_query(api_url, model, query, chat_history)
        hyde_results = retrieval_pipeline.similarity_search(hyde_query, k=max_contexts)
        base_results = base_results + hyde_results
    
    # 3. 神经重排
    if enable_reranking and reranker:
        scored_results = reranker.rank(query, base_results)
        final_results = [result for _, result in scored_results][:max_contexts]
    else:
        final_results = base_results[:max_contexts]
        
    return final_results
def _generate_hyde_query(api_url, model, query, history):
    # 通过LLM生成假设性回答作为查询扩展
    prompt = f"""基于以下对话历史和用户问题，生成一个假设性回答：
    
    对话历史:
    {history}
    
    用户问题: {query}
    
    生成的假设回答:"""
    
    # 调用Ollama API生成
    response = requests.post(api_url, json={
        "model": model,
        "prompt": prompt,
        "stream": False
    })
    return response.json().get("response", query)