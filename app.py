import streamlit as st
import requests
import json
import os
import torch
import re
from pathlib import Path
import tempfile
import uuid
import time
import logging
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.retrievers import BaseRetriever
from sentence_transformers import CrossEncoder
from typing import List

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# AI文本检测功能
def detect_ai_text(content: str, api_url: str = "http://localhost:5000/api/v1/detect") -> dict:
    """
    检测文本是否为AI生成
    
    Args:
        content: 要检测的文本内容
        api_url: AI检测API的URL
        
    Returns:
        dict: 检测结果
    """
    try:
        response = requests.post(
            api_url,
            json={"content": content},
            headers={"Content-Type": "application/json"},
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            logger.info(f"AI检测成功: {result.get('ai_probability', 0):.2f}")
            return result
        else:
            logger.error(f"AI检测API请求失败: {response.status_code} - {response.text}")
            return {
                "success": False,
                "ai_probability": 0.0,
                "human_probability": 1.0,
                "content_type": "unknown",
                "confidence": 0.0,
                "error": f"API请求失败: {response.status_code}"
            }
    except requests.exceptions.RequestException as e:
        logger.error(f"AI检测API连接错误: {str(e)}")
        return {
            "success": False,
            "ai_probability": 0.0,
            "human_probability": 1.0,
            "content_type": "unknown",
            "confidence": 0.0,
            "error": f"连接错误: {str(e)}"
        }
    except Exception as e:
        logger.error(f"AI检测处理错误: {str(e)}")
        return {
            "success": False,
            "ai_probability": 0.0,
            "human_probability": 1.0,
            "content_type": "unknown",
            "confidence": 0.0,
            "error": f"处理错误: {str(e)}"
        }

def detect_source_content(docs: List, api_url: str = "http://localhost:5000/api/v1/detect") -> dict:
    """
    检测引用来源内容的AI生成概率
    
    Args:
        docs: 检索到的文档列表
        api_url: AI检测API的URL
        
    Returns:
        dict: 检测结果汇总
    """
    if not docs:
        return {
            "success": False,
            "ai_probability": 0.0,
            "human_probability": 1.0,
            "content_type": "no_sources",
            "confidence": 0.0,
            "error": "没有引用来源"
        }
    
    # 提取所有文档内容
    all_content = []
    for doc in docs:
        content = doc.page_content.strip()
        if len(content) > 50:  # 只检测有意义的文本
            all_content.append(content)
    
    if not all_content:
        return {
            "success": False,
            "ai_probability": 0.0,
            "human_probability": 1.0,
            "content_type": "no_content",
            "confidence": 0.0,
            "error": "没有有效内容"
        }
    
    # 合并内容进行检测（限制长度避免API限制）
    combined_content = "\n\n".join(all_content[:3])  # 只取前3个文档
    if len(combined_content) > 2000:
        combined_content = combined_content[:2000] + "..."
    
    # 调用AI检测API
    detection_result = detect_ai_text(combined_content, api_url)
    
    # 添加来源信息
    detection_result["source_count"] = len(docs)
    detection_result["content_length"] = len(combined_content)
    detection_result["sources"] = [doc.metadata.get('source', '未知来源') for doc in docs]
    
    return detection_result

# 解决文件锁定问题
def delete_file_with_retry(file_path, max_retries=5, delay=1):
    """尝试删除文件，如果失败则重试"""
    for i in range(max_retries):
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                return True
        except (PermissionError, FileNotFoundError, OSError) as e:
            logger.warning(f"删除文件失败({i+1}/{max_retries}): {file_path}, 错误: {str(e)}")
            time.sleep(delay)
    return False

# 加载环境变量
dotenv_loaded = False
try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv())
    dotenv_loaded = True
except ImportError:
    pass

try:
    torch.classes.__path__ = [os.path.join(torch.__path__[0], torch.classes.__file__)]
except Exception:
    pass

# 配置API和模型
OLLAMA_BASE_URL = os.getenv("OLLAMA_API_URL", "http://localhost:11434")
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"  # 使用聊天API而非generate
DEFAULT_MODEL = os.getenv("MODEL", "deepseek-r1:latest")                                                      #Make sure you have it installed in ollama
EMBEDDINGS_MODEL = "nomic-embed-text:latest"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# 显存管理模块
def manage_vram():
    """尝试管理GPU显存使用"""
    if not torch.cuda.is_available():
        logger.warning("GPU不可用，跳过显存管理")
        return
    
    try:
        # 清理PyTorch缓存
        torch.cuda.empty_cache()
        
        # 设置GPU内存分配策略
        fraction = float(os.getenv("CUDA_MEMORY_FRACTION", "0.8"))
        torch.cuda.set_per_process_memory_fraction(fraction)
        
        # 设置Ollama显存优化参数
        os.environ["OLLAMA_NUM_GPU"] = "1"  # 限制使用1个GPU
        os.environ["OLLAMA_GPU_LAYERS"] = os.getenv("GPU_LAYERS", "10")  # 控制传输到GPU的层数
        
        mem_info = torch.cuda.mem_get_info()
        if mem_info:
            free_mem = mem_info[0] / (1024 ** 3)
            logger.info(f"显存清理完成, 可用显存: {free_mem:.2f}GB")
    except Exception as e:
        logger.error(f"显存管理失败: {str(e)}")

# 在初始阶段立即调用显存管理
manage_vram()

# 全局变量初始化
device = "cuda" if torch.cuda.is_available() else "cpu"
reranker = None

# 尝试加载重排模型
if torch.cuda.is_available() or torch.backends.mps.is_available():
    try:
        reranker = CrossEncoder(CROSS_ENCODER_MODEL, device=device)
        logger.info(f"神经重排模型加载成功 ({device})")
    except Exception as e:
        logger.error(f"神经重排模型加载失败: {str(e)}")
else:
    logger.warning("GPU未启用，神经重排将被禁用")

# Streamlit 页面配置
st.set_page_config(
    page_title="校园知识库问答系统",
    layout="wide",
    page_icon="🎓"
)

# 自定义CSS样式 - 校园主题
st.markdown("""
    <style>
        :root {
            --primary-color: #1e88e5;   /* 深蓝色 */
            --secondary-color: #43a047; /* 绿色 */
            --accent-color: #ff9800;   /* 橙色 */
            --warning-color: #f44336;
            --danger-color: #d32f2f;
            --success-color: #4caf50;
            --info-color: #2196f3;
            --light-bg: #f8f9fa;
            --card-bg: #ffffff;
            --border-color: #e0e0e0;
        }
        
        .stApp { 
            background: linear-gradient(135deg, #f7f4e9 0%, #f0e68c 100%);
            font-family: 'Microsoft YaHei', 'PingFang SC', 'Helvetica Neue', sans-serif;
            min-height: 100vh;
        }
        
        .main-container {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            border-radius: 20px;
            margin: 20px;
            padding: 30px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
        }
        
        .header-title {
            background: linear-gradient(135deg, var(--primary-color), var(--secondary-color));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            text-align: center;
            padding: 20px 0;
            margin-bottom: 30px;
            font-size: 2.5rem;
            font-weight: 700;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
            position: relative;
        }
        
        .header-title::after {
            content: '';
            position: absolute;
            bottom: 0;
            left: 50%;
            transform: translateX(-50%);
            width: 100px;
            height: 4px;
            background: linear-gradient(90deg, var(--primary-color), var(--secondary-color));
            border-radius: 2px;
        }
        
        .stChatMessage { 
            border-radius: 20px; 
            padding: 20px; 
            margin: 15px 0;
            box-shadow: 0 8px 25px rgba(0,0,0,0.1);
            max-width: 85%;
            position: relative;
            transition: all 0.3s ease;
            border: 1px solid var(--border-color);
        }
        
        .stChatMessage:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 35px rgba(0,0,0,0.15);
        }
        
        .stChatMessage.user { 
            background: linear-gradient(135deg, #e3f2fd, #bbdefb);
            border-left: 5px solid var(--primary-color);
            margin-left: 15%;
            animation: slideInLeft 0.5s ease-out;
        }
        
        .stChatMessage.assistant { 
            background: linear-gradient(135deg, #e8f5e8, #c8e6c9);
            border-left: 5px solid var(--secondary-color);
            margin-right: 15%;
            animation: slideInRight 0.5s ease-out;
        }
        
        @keyframes slideInLeft {
            from { opacity: 0; transform: translateX(-30px); }
            to { opacity: 1; transform: translateX(0); }
        }
        
        @keyframes slideInRight {
            from { opacity: 0; transform: translateX(30px); }
            to { opacity: 1; transform: translateX(0); }
        }
        
        .stButton>button { 
            background: linear-gradient(135deg, var(--primary-color), #1565c0);
            color: white;
            font-weight: 600;
            border-radius: 15px;
            padding: 12px 25px;
            border: none;
            box-shadow: 0 4px 15px rgba(30, 136, 229, 0.3);
            transition: all 0.3s ease;
            font-size: 14px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        
        .stButton>button:hover {
            transform: translateY(-3px);
            box-shadow: 0 8px 25px rgba(30, 136, 229, 0.4);
            background: linear-gradient(135deg, #1976d2, #1565c0);
        }
        
        .stButton>button:active {
            transform: translateY(-1px);
        }
        
        .sidebar .block-container {
            padding-top: 20px;
            padding-right: 20px;
        }
        
        .stSidebar {
            background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
            box-shadow: 5px 0 20px rgba(0,0,0,0.1);
            border-right: 2px solid var(--primary-color);
            backdrop-filter: blur(10px);
        }
        
        .sidebar-header {
            background: linear-gradient(135deg, var(--primary-color), var(--secondary-color));
            color: white;
            padding: 20px;
            border-radius: 15px;
            margin-bottom: 20px;
            text-align: center;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        
        .campus-note {
            padding: 15px 20px;
            margin: 20px 0;
            border-radius: 15px;
            background: linear-gradient(135deg, #fff3e0, #ffe0b2);
            font-size: 15px;
            border-left: 5px solid var(--accent-color);
            box-shadow: 0 5px 15px rgba(255, 152, 0, 0.2);
            position: relative;
            overflow: hidden;
        }
        
        .campus-note::before {
            content: '📢';
            position: absolute;
            top: 10px;
            right: 15px;
            font-size: 20px;
            opacity: 0.3;
        }
        
        .source-badge {
            padding: 6px 12px;
            background: linear-gradient(135deg, #e3f2fd, #bbdefb);
            border-radius: 20px;
            font-size: 12px;
            display: inline-block;
            margin: 5px 8px 0 0;
            border: 2px solid var(--primary-color);
            font-weight: 600;
            color: var(--primary-color);
            transition: all 0.3s ease;
        }
        
        .source-badge:hover {
            transform: scale(1.05);
            box-shadow: 0 3px 10px rgba(30, 136, 229, 0.3);
        }
        
        .school-highlight {
            background: linear-gradient(135deg, #fff3e0, #ffe0b2);
            padding: 3px 8px;
            border-radius: 8px;
            font-weight: 700;
            color: var(--accent-color);
            border: 1px solid var(--accent-color);
        }
        
        .school-banner {
            width: 100%;
            background: linear-gradient(135deg, var(--primary-color), var(--secondary-color));
            color: white;
            padding: 20px;
            text-align: center;
            font-size: 18px;
            font-weight: 700;
            border-radius: 15px;
            margin-bottom: 25px;
            box-shadow: 0 8px 25px rgba(0,0,0,0.15);
            position: relative;
            overflow: hidden;
        }
        
        .school-banner::before {
            content: '';
            position: absolute;
            top: -50%;
            left: -50%;
            width: 200%;
            height: 200%;
            background: linear-gradient(45deg, transparent, rgba(255,255,255,0.1), transparent);
            animation: shimmer 3s infinite;
        }
        
        @keyframes shimmer {
            0% { transform: translateX(-100%) translateY(-100%) rotate(45deg); }
            100% { transform: translateX(100%) translateY(100%) rotate(45deg); }
        }
        
        .school-icon {
            font-size: 28px;
            margin-right: 12px;
            vertical-align: middle;
            animation: bounce 2s infinite;
        }
        
        @keyframes bounce {
            0%, 20%, 50%, 80%, 100% { transform: translateY(0); }
            40% { transform: translateY(-10px); }
            60% { transform: translateY(-5px); }
        }
        
        .school-footer {
            text-align: center;
            font-size: 13px;
            color: #6c757d;
            padding: 20px 0;
            margin-top: 30px;
            border-top: 2px solid var(--border-color);
            background: linear-gradient(135deg, #f8f9fa, #e9ecef);
            border-radius: 10px;
        }
        
        .department-label {
            background: linear-gradient(135deg, #e3f2fd, #bbdefb);
            padding: 10px 18px;
            border-radius: 25px;
            font-size: 14px;
            color: var(--primary-color);
            display: inline-block;
            margin: 5px;
            border: 2px solid var(--primary-color);
            font-weight: 600;
            transition: all 0.3s ease;
            cursor: pointer;
            position: relative;
            overflow: hidden;
            user-select: none;
        }
        
        .department-label::before {
            content: '';
            position: absolute;
            top: 0;
            left: -100%;
            width: 100%;
            height: 100%;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.4), transparent);
            transition: left 0.5s;
        }
        
        .department-label:hover {
            transform: translateY(-3px) scale(1.05);
            box-shadow: 0 8px 20px rgba(30, 136, 229, 0.4);
            background: linear-gradient(135deg, #1976d2, #1565c0);
            color: white;
            border-color: #1976d2;
        }
        
        .department-label:hover::before {
            left: 100%;
        }
        
        .department-label:active {
            transform: translateY(-1px) scale(1.02);
        }
        
        .quick-nav {
            background: linear-gradient(135deg, #f8f9fa, #e9ecef);
            padding: 25px;
            border-radius: 20px;
            margin: 25px 0;
            box-shadow: 0 8px 25px rgba(0,0,0,0.1);
            border: 2px solid var(--border-color);
            position: relative;
            overflow: hidden;
        }
        
        .quick-nav::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: linear-gradient(90deg, var(--primary-color), var(--secondary-color), var(--accent-color));
        }
        
        .quick-nav h4 {
            color: var(--primary-color);
            margin-bottom: 10px;
            font-weight: 700;
            text-align: center;
            font-size: 1.3rem;
            text-shadow: 1px 1px 2px rgba(0,0,0,0.1);
        }
        
        .gpu-warning {
            background: linear-gradient(135deg, #ffebee, #ffcdd2);
            border-radius: 10px;
            padding: 15px;
            margin: 15px 0;
            font-weight: 600;
            border: 2px solid var(--warning-color);
            color: var(--danger-color);
        }
        
        .status-card {
            background: var(--card-bg);
            padding: 15px;
            border-radius: 10px;
            margin: 10px 0;
            box-shadow: 0 3px 10px rgba(0,0,0,0.1);
            border-left: 4px solid var(--primary-color);
        }
        
        .progress-container {
            background: var(--light-bg);
            border-radius: 10px;
            padding: 15px;
            margin: 15px 0;
            box-shadow: 0 3px 10px rgba(0,0,0,0.1);
        }
        
        .file-upload-area {
            border: 2px dashed var(--primary-color);
            border-radius: 15px;
            padding: 30px;
            text-align: center;
            background: linear-gradient(135deg, #f8f9fa, #e9ecef);
            transition: all 0.3s ease;
            margin: 15px 0;
        }
        
        .file-upload-area:hover {
            border-color: var(--secondary-color);
            background: linear-gradient(135deg, #e8f5e8, #c8e6c9);
            transform: scale(1.02);
        }
        
        .chat-input {
            border-radius: 20px;
            border: 2px solid var(--border-color);
            padding: 15px 20px;
            font-size: 16px;
            transition: all 0.3s ease;
        }
        
        .chat-input:focus {
            border-color: var(--primary-color);
            box-shadow: 0 0 0 3px rgba(30, 136, 229, 0.1);
        }
        
        .success-message {
            background: linear-gradient(135deg, #e8f5e8, #c8e6c9);
            color: var(--success-color);
            padding: 15px;
            border-radius: 10px;
            border-left: 4px solid var(--success-color);
            margin: 15px 0;
            font-weight: 600;
        }
        
        .error-message {
            background: linear-gradient(135deg, #ffebee, #ffcdd2);
            color: var(--danger-color);
            padding: 15px;
            border-radius: 10px;
            border-left: 4px solid var(--danger-color);
            margin: 15px 0;
            font-weight: 600;
        }
        
        .warning-message {
            background: linear-gradient(135deg, #fff3e0, #ffe0b2);
            color: var(--accent-color);
            padding: 15px;
            border-radius: 10px;
            border-left: 4px solid var(--accent-color);
            margin: 15px 0;
            font-weight: 600;
        }
        
        .info-message {
            background: linear-gradient(135deg, #e3f2fd, #bbdefb);
            color: var(--info-color);
            padding: 15px;
            border-radius: 10px;
            border-left: 4px solid var(--info-color);
            margin: 15px 0;
            font-weight: 600;
        }
        
        @media (max-width: 768px) {
            .stChatMessage.user, .stChatMessage.assistant {
                max-width: 95%;
                margin-left: 5%;
                margin-right: 5%;
            }
            
            .header-title {
                font-size: 1.8rem;
            }
            
            .main-container {
                margin: 10px;
                padding: 20px;
            }
        }
        
        /* 滚动条美化 */
        ::-webkit-scrollbar {
            width: 8px;
        }
        
        ::-webkit-scrollbar-track {
            background: #f1f1f1;
            border-radius: 4px;
        }
        
        ::-webkit-scrollbar-thumb {
            background: linear-gradient(135deg, var(--primary-color), var(--secondary-color));
            border-radius: 4px;
        }
        
        ::-webkit-scrollbar-thumb:hover {
            background: linear-gradient(135deg, #1976d2, #388e3c);
        }
        
        /* 加载动画 */
        .loading-spinner {
            display: inline-block;
            width: 20px;
            height: 20px;
            border: 3px solid rgba(30, 136, 229, 0.3);
            border-radius: 50%;
            border-top-color: var(--primary-color);
            animation: spin 1s ease-in-out infinite;
        }
        
        @keyframes spin {
            to { transform: rotate(360deg); }
        }
        
        /* 卡片悬停效果 */
        .hover-card {
            transition: all 0.3s ease;
        }
        
        .hover-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 10px 30px rgba(0,0,0,0.15);
        }
        
        /* 快速导航标签动画 */
        .department-label {
            animation: fadeInUp 0.6s ease-out;
        }
        
        .department-label:nth-child(1) { animation-delay: 0.1s; }
        .department-label:nth-child(2) { animation-delay: 0.2s; }
        .department-label:nth-child(3) { animation-delay: 0.3s; }
        .department-label:nth-child(4) { animation-delay: 0.4s; }
        .department-label:nth-child(5) { animation-delay: 0.5s; }
        .department-label:nth-child(6) { animation-delay: 0.6s; }
        .department-label:nth-child(7) { animation-delay: 0.7s; }
        .department-label:nth-child(8) { animation-delay: 0.8s; }
        
        @keyframes fadeInUp {
            from {
                opacity: 0;
                transform: translateY(20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
    </style>
    
    <script>
        // 快速导航标签点击功能
        function initializeQuickNav() {
            const labels = document.querySelectorAll('.department-label');
            labels.forEach(function(label) {
                label.addEventListener('click', function() {
                    const question = this.getAttribute('data-question');
                    if (question) {
                        // 查找聊天输入框并填充内容
                        const chatInput = document.querySelector('input[placeholder*="校园"], textarea[placeholder*="校园"]');
                        if (chatInput) {
                            chatInput.value = question;
                            chatInput.focus();
                            // 触发输入事件
                            const event = new Event('input', { bubbles: true });
                            chatInput.dispatchEvent(event);
                        }
                    }
                });
            });
        }
        
        // 页面加载完成后初始化
        if (document.readyState === 'loading') {
            document.addEventListener('DOMContentLoaded', initializeQuickNav);
        } else {
            initializeQuickNav();
        }
        
        // 监听Streamlit的页面更新
        if (typeof window.parent !== 'undefined' && window.parent.postMessage) {
            window.addEventListener('message', function(event) {
                if (event.data && event.data.type === 'streamlit:render') {
                    setTimeout(initializeQuickNav, 100);
                }
            });
        }
    </script>
""", unsafe_allow_html=True)

# 自定义检索器类
from langchain.schema import BaseRetriever
from typing import List

class MyRetriever:
    def __init__(self, vectorstore, k=10):
        self._store = vectorstore  # 使用不同名称避免冲突
        self.k = k
        
    def get_relevant_documents(self, query: str) -> List:
        """检索相关文档"""
        if not hasattr(self, '_store') or not self._store:
            logger.error("向量库未初始化")
            return []
        
        try:
            # 使用直接的相似度搜索方法
            return self._store.similarity_search(query, k=self.k)
        except AttributeError as e:
            logger.error(f"检索时发生错误: {str(e)}")
            logger.debug(f"向量库对象详情: {dir(self._store)}")
            return []
    @property
    def vectorstore(self):
        """提供兼容性访问属性"""
        return self._store

# 文档处理函数 - 处理用户上传的文件
def process_documents(uploaded_files, embed_model_name, base_url) -> FAISS:
    """处理用户上传的文档并创建向量存储"""
    documents = []
    temp_files = []
    
    # 在创建嵌入模型前强制清理显存
    manage_vram()
    
    for file in uploaded_files:
        # 创建唯一的临时文件路径
        suffix = Path(file.name).suffix
        temp_file_path = None
        
        try:
            # 在系统临时目录创建文件
            temp_dir = tempfile.gettempdir()
            temp_file_path = os.path.join(temp_dir, f'upload_{uuid.uuid4().hex}{suffix}')
            
            # 写入文件内容
            with open(temp_file_path, 'wb') as f:
                f.write(file.getvalue())
            temp_files.append(temp_file_path)
                
            # 根据文件类型加载文档
            if file.type == "application/pdf" or file.name.lower().endswith('.pdf'):
                logger.info(f"处理PDF文件: {file.name}")
                loader = PyPDFLoader(temp_file_path)
                file_docs = loader.load()
                documents.extend(file_docs)
            elif file.type == "text/plain" or file.name.lower().endswith('.txt'):
                logger.info(f"处理文本文件: {file.name}")
                loader = TextLoader(temp_file_path, encoding='utf-8')
                file_docs = loader.load()
                documents.extend(file_docs)
            elif (file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document" or
                  file.name.lower().endswith('.docx')):
                logger.info(f"处理DOCX文件: {file.name}")
                loader = Docx2txtLoader(temp_file_path)
                file_docs = loader.load()
                documents.extend(file_docs)
            else:
                warn_msg = f"⚠️ 不支持的文件格式: {file.name}"
                logger.warning(warn_msg)
                st.warning(warn_msg)
                continue
                
        except Exception as e:
            error_msg = f"加载文档 {file.name} 出错: {str(e)}"
            logger.error(error_msg)
            st.error(error_msg)
        finally:
            # 清理临时文件
            if temp_file_path:
                success = delete_file_with_retry(temp_file_path)
                if not success:
                    logger.error(f"无法删除临时文件: {temp_file_path}")
    
    if not documents:
        logger.error("没有找到可处理的文档")
        return None
    else:
        logger.info(f"共处理 {len(documents)} 个文档段落")
    
    # 文本切分
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=200,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，"]
    )
    chunks = text_splitter.split_documents(documents)
    logger.info(f"文档切分后得到 {len(chunks)} 个块")
    
    # 显示进度条
    progress_bar = st.progress(0, "创建知识库索引...")
    total = len(chunks)
    
    try:
        # 初始化嵌入模型
        embeddings = OllamaEmbeddings(
            model=embed_model_name,
            base_url=base_url
        )
        
        # 分批处理文档块
        batch_size = 20
        vectorstore = None
        
        for i in range(0, total, batch_size):
            batch_end = min(i + batch_size, total)
            batch = chunks[i:batch_end]
            
            if i == 0:
                # 第一批创建新的向量存储
                vectorstore = FAISS.from_documents(batch, embeddings)
            else:
                # 后续批次添加到现有存储
                vectorstore.add_documents(batch)
            
            # 更新进度
            progress = min(1.0, batch_end / total)
            progress_bar.progress(progress, f"处理文档块 {batch_end}/{total}")
            time.sleep(0.1)
        
        progress_bar.progress(1.0, "知识库构建完成!")
        time.sleep(0.5)
        progress_bar.empty()
        return vectorstore
    
    except Exception as e:
        error_msg = f"创建知识库时出错: {str(e)}"
        logger.error(error_msg)
        st.error(error_msg)
        return None

# 文档检索函数 - 查询相关知识文档
def retrieve_documents(
    query: str,
    retriever,
    chat_history: str = "",
    reranker=None,
    enable_hyde: bool = True,
    enable_reranking: bool = True,
    max_contexts: int = 3,
) -> List:
    """检索与查询相关的文档并应用重排技术"""
    logger.info(f"检索查询: {query}")
    
    # 基础检索
    try:
        base_results = retriever.get_relevant_documents(query)
    except Exception as e:
        logger.error(f"检索失败: {str(e)}")
        base_results = []
    
    if not base_results:
        logger.warning("未找到相关文档")
        return []
    
    logger.info(f"初始检索结果: {len(base_results)} 个文档")
    
    # HyDE 查询扩展 - 直接使用LLM函数已被移除
    
    # 神经重排
    if enable_reranking and reranker and base_results:
        try:
            # 准备重排数据: [(文档内容, 查询)]
            pairs = [(doc.page_content, query) for doc in base_results]
            
            # 使用CrossEncoder进行重排打分
            scores = reranker.predict(pairs)
            
            # 组合文档与分数
            scored_docs = list(zip(scores, base_results))
            
            # 按分数降序排序
            scored_docs.sort(key=lambda x: x[0], reverse=True)
            
            # 选择前max_contexts个文档
            final_results = [doc for _, doc in scored_docs][:max_contexts]
            logger.info(f"重排后选择 {len(final_results)} 个文档")
            return final_results
        except Exception as e:
            error_msg = f"重排错误: {str(e)}"
            logger.error(error_msg)
            # st.warning("神经重排功能暂时不可用")
            return base_results[:max_contexts]
    else:
        logger.info(f"直接返回前 {max_contexts} 个文档")
        return base_results[:max_contexts]

# 修改后的生成聊天响应函数
def generate_chat_response(messages, model_name, temperature=0.3) -> str:
    """生成聊天式响应"""
    try:
        # 在请求前调用显存管理
        manage_vram()
        
        # 添加显存优化参数
        options = {
            "temperature": temperature,
            "num_gpu": 1,  # 限制GPU使用数量
            "gpu_layers": int(os.getenv("OLLAMA_GPU_LAYERS", "10"))
        }
        
        response = requests.post(
            OLLAMA_CHAT_URL,
            json={
                "model": model_name,
                "messages": messages,
                "stream": False,
                "options": options  # 使用优化后的参数
            },
            timeout=180
        )
        
        # 显存不足处理
        if response.status_code != 200:
            error_text = response.text.lower()
            if "unable to allocate" in error_text or "out of memory" in error_text:
                logger.warning(f"显存不足! 错误: {response.text}")
                
                # 尝试降低GPU使用层极客时间
                current_layers = int(os.getenv("OLLAMA_GPU_LAYERS", "10"))
                new_layers = max(0, current_layers - 5)
                os.environ["OLLAMA_GPU_LAYERS"] = str(new_layers)
                
                return (
                    "<div class='gpu-warning'>"
                    "⚠️ 系统资源不足导致无法回答问题。<br>"
                    "已自动调低GPU使用量，请尝试:<br>"
                    "1. 简化您的查询<br>"
                    "2. 稍后重试<br>"
                    "3. 在侧边栏使用更小模型"
                    "</div>"
                )
        
        if response.status_code == 200:
            data = response.json()
            return data.get("message", {}).get("content", "").strip()
        else:
            error_msg = f"API 错误 (HTTP {response.status_code}): {response.text}"
            logger.error(error_msg)
            return "抱歉，处理您的请求时出现错误，请稍后再试。"
    
    except requests.exceptions.RequestException as e:
        logger.error(f"请求异常: {str(e)}")
        return "无法连接到语言模型服务，请检查服务状态。"

# Markdown格式整理函数 - 校园版本
def format_markdown(text: str) -> str:
    """整理Markdown格式，增强可读性（校园主题）"""
    # 改进标题格式
    text = re.sub(r'^(#+)\s*([^\n]+)', lambda m: f"{m.group(1)} {m.group(2).strip()}", text, flags=re.MULTILINE)
    
    # 改进列表格式
    text = re.sub(r'(^|\n)(\d+\.|\*)\s+', r'\1\2 ', text)
    
    # 添加校园关键词高亮
    school_keywords = ["课程表", "考试", "学分", "选课", "图书馆", "奖学金", "导师"]
    for keyword in school_keywords:
        text = text.replace(keyword, f"**:orange[{keyword}]**")
    
    # 添加重要信息标记
    important_keywords = ["期限","截止", "注意事项", "说明", "报名"]
    
    for keyword in important_keywords:
        text = re.sub(rf'({keyword})', r'<span class="school-highlight">\1</span>', text, flags=re.IGNORECASE)
    
    # 添加校园提示框
    if "重要通知" not in text:
        text += f"""
        <div class="campus-note">
        📢 <strong>温馨提示：</strong><br>
        以上信息来源于开发者自主搭建的校园知识库，有可能存在信息错误，更新不及时等问题，针对详情请咨询相关事宜负责老师或学生。
        </div>
        """
    
    # 添加来源标识 - 修复正则表达式，避免匹配到上下文信息
    source_pattern = re.compile(r'^来源[：:]\s*(.+?)\s*$', re.MULTILINE)
    sources = source_pattern.findall(text)
    if sources:
        text = source_pattern.sub('', text)  # 移除原始来源文本
        text += f"""
        <div style="margin-top: 15px;">
            <strong>📚 信息来源：</strong>
            {' '.join([f'<span class="source-badge">{src}</span>' for src in sources])}
        </div>
        """
    
    return text.strip()

# 管理会话状态
def initialize_session_state():
    """初始化会话状态"""
    if "messages" not in st.session_state:
        st.session_state.messages = [{
            "role": "assistant",
            "content": "您好！我是校园知识助手，可以查询教学计划、规章制度、办事指南等内容。请提出您的校园相关问题，或上传自带学校文件来构建专属知识库。"
        }]
    if "retriever" not in st.session_state:
        st.session_state.retriever = None
    if "rag_enabled" not in st.session_state:
        st.session_state.rag_enabled = True
    if "documents_processed" not in st.session_state:
        st.session_state.documents_processed = False
    if "enable_reranking" not in st.session_state:
        st.session_state.enable_reranking = True if reranker else False
    if "temperature" not in st.session_state:
        st.session_state.temperature = 0.3
    if "max_contexts" not in st.session_state:
        st.session_state.max_contexts = 3
    if "model_available" not in st.session_state:
        st.session_state.model_available = True
    # 新增模型名称状态
    if "model_name" not in st.session_state:
        st.session_state.model_name = DEFAULT_MODEL
    # AI检测服务状态
    if "ai_detect_enabled" not in st.session_state:
        st.session_state.ai_detect_enabled = True
    if "ai_detect_url" not in st.session_state:
        st.session_state.ai_detect_url = "http://localhost:5000/api/v1/detect"

# 测试Ollama连接
def test_ollama_connection():
    """测试Ollama服务是否可用"""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
        if response.status_code == 200:
            models = [model["name"] for model in response.json().get("models", [])]
            logger.info(f"可用的模型: {', '.join(models)}")
            return True
        else:
            logger.error(f"模型列表请求失败: HTTP {response.status_code}")
            return False
    except Exception as e:
        logger.error(f"连接测试失败: {str(e)}")
        return False

# 初始化会话状态
initialize_session_state()

# 侧边栏配置
with st.sidebar:
    # 侧边栏头部
    st.markdown("""
    <div class="sidebar-header">
        <div class="school-icon">🏫</div>
        <h3 style="margin: 0; color: white;">校园知识库系统</h3>
        <p style="margin: 5px 0 0 0; opacity: 0.9; font-size: 14px;">上传学校文档构建专属知识库</p>
    </div>
    """, unsafe_allow_html=True)

    # 上传文件区域
    st.markdown("---")
    st.subheader("📁 文档上传")
    st.markdown("**支持格式：** PDF、DOCX、TXT")
    
    uploaded_files = st.file_uploader(
        "选择校园文档",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        help="上传学生手册、教学大纲、规章制度等学校文档"
    )
    
    if uploaded_files and not st.session_state.documents_processed:
        with st.spinner("文档处理中，请稍候..."):
            try:
                vectorstore = process_documents(uploaded_files, EMBEDDINGS_MODEL, OLLAMA_BASE_URL)
                if vectorstore:
                    # 创建简单的对象包装
                    logger.info("向量库创建成功, 创建检索器")
                    retriever = MyRetriever(vectorstore, k=10)
                    
                    # 测试检索功能
                    test_query = "校园规章制度"
                    test_results = retriever.get_relevant_documents(test_query)
                    
                    if test_results:
                        logger.info(f"测试检索成功, 返回 {len(test_results)} 个结果")
                        st.session_state.retriever = retriever
                        st.session_state.documents_processed = True
                        st.markdown("""
                        <div class="success-message">
                            ✅ 校园知识库构建完成! 📚
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        logger.warning("测试查询未返回结果")
                        st.markdown("""
                        <div class="warning-message">
                            ⚠️ 知识库构建完成但未找到相关文档
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    error_msg = "向量库创建失败"
                    logger.error(error_msg)
                    st.markdown(f"""
                    <div class="error-message">
                        ❌ {error_msg}
                    </div>
                    """, unsafe_allow_html=True)
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                logger.error(f"文件处理出错: {str(e)}\n{tb}")
                st.markdown(f"""
                <div class="error-message">
                    ❌ 文档处理错误: {str(e)}
                </div>
                """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.subheader("⚙️ 查询设置")
    
    st.session_state.rag_enabled = st.checkbox("启用知识库检索", value=True, 
                                             help="使用上传的学校文档增强回答准确性")
    
    if reranker:
        st.session_state.enable_reranking = st.checkbox("启用结果重排", value=True,
                                                 help="根据相关性对检索结果重新排序")
    else:
        st.session_state.enable_reranking = False
        # st.warning("⚠️ 神经重排不可用")
    
    st.session_state.temperature = st.slider("回答灵活性", 0.0, 1.0, 0.3, 0.05, 
                                           help="值越低回答越严谨，值越高越有创造性")
    st.session_state.max_contexts = st.slider("参考文档数量", 1, 50, 8,
                                           help="回答参考的来源文档数量")
    
    # === AI检测服务配置 ===
    st.markdown("---")
    st.subheader("🔍 AI检测服务")
    
    # AI检测服务配置
    ai_detect_enabled = st.checkbox("启用AI生成检测", value=True,
                                   help="检测引用来源文本是否为AI生成")
    
    ai_detect_url = st.text_input("AI检测服务地址", 
                                  value="http://localhost:5000/api/v1/detect",
                                  help="AI文本检测API的完整URL地址")
    
    if ai_detect_enabled:
        # 测试AI检测服务连接
        if st.button("测试AI检测服务", type="secondary"):
            with st.spinner("测试AI检测服务连接..."):
                test_result = detect_ai_text("这是一个测试文本，用于验证AI检测服务是否正常工作。", ai_detect_url)
                if test_result.get("success", False):
                    st.success(f"✅ AI检测服务连接成功！\n检测结果: {test_result.get('ai_probability', 0):.3f}")
                else:
                    st.error(f"❌ AI检测服务连接失败！\n错误: {test_result.get('error', '未知错误')}")
    
    # 将配置保存到session state
    st.session_state.ai_detect_enabled = ai_detect_enabled
    st.session_state.ai_detect_url = ai_detect_url
    
    # === 显存管理和模型选择 ===
    st.markdown("---")
    st.subheader("🖥️ 系统管理")
    
    # GPU内存状态显示
    if torch.cuda.is_available():
        try:
            mem_info = torch.cuda.mem_get_info()
            if mem_info:
                total_mem = mem_info[1] / (1024 ** 3)
                free_mem = mem_info[0] / (1024 ** 3)
                used_percent = (1 - free_mem/total_mem) * 100
                
                # 状态条颜色
                status_color = "green"
                if used_percent > 85:
                    status_color = "red"
                elif used_percent > 70:
                    status_color = "orange"
                
                st.markdown(
                    f"<span style='color: {status_color}; font-weight: bold;'>"
                    f"GPU显存状态: 可用 {free_mem:.2f}GB / 总量 {total_mem:.2f}GB ({used_percent:.1f}%已用)"
                    "</span>",
                    unsafe_allow_html=True
                )
        except Exception as e:
            st.warning(f"获取GPU状态失败: {str(e)}")
    
    # GPU层数控制
    gpu_layers = st.slider("GPU加速层数", 0, 40, 
                         value=int(os.getenv("OLLAMA_GPU_LAYERS", "10")),
                         help="减少层数可降低显存使用 (0=使用CPU)")
    os.environ["OLLAMA_GPU_LAYERS"] = str(gpu_layers)
    
    # 显存清理按钮
    if st.button("🧹 清理显存缓存", use_container_width=True):
        with st.spinner("清理显存中..."):
            manage_vram()
            st.success("显存清理完成!")
            
    # 模型选择器
    st.markdown("---")
    st.subheader("🔧 模型设置")
    model_options = [
        "deepseek-r1:latest",         # 默认模型
        "qwen:7b",                # 高效中文推理
        "phi:latest",             # 低显存选项
        "mistral:7b",             # 高质量英文模型
        "deepseek-coder:0.3b"     # 程序相关
    ]
    
    # 确保当前模型在选项中，如果不在则使用默认模型
    if st.session_state.model_name not in model_options:
        st.session_state.model_name = DEFAULT_MODEL
    
    # 获取当前选项索引
    try:
        default_index = model_options.index(st.session_state.model_name)
    except ValueError:
        default_index = 0
    
    # 创建模型选择器
    new_model = st.selectbox(
        "选择语言模型",
        model_options,
        index=default_index,
        help=" 大模型需更高显存，如遇到问题请选择小模型 "
             " deepseek-r1:latest 默认模型 "
             " qwen:7b 高效中文推理 "
             " phi:latest 低显存选项 "
             " mistral:7b 高质量英文模型 "
             " deepseek-coder:0.3b 程序相关 "

    )
    
    # 更新会话状态
    st.session_state.model_name = new_model
    
    # 清空对话按钮
    if st.button("♻️ 清空对话记录", use_container_width=True, help="清除当前对话记录"):
        st.session_state.messages = [st.session_state.messages[0]]  # 保留欢迎消息
        st.success("对话已清空!")
    
    # === 系统状态显示 ===
    st.markdown("---")
    st.subheader("📊 系统状态")
    
    # 测试连接按钮
    if st.button("🔌 测试服务连接", use_container_width=True, key="test_connection"):
        with st.spinner("检查服务连接..."):
            if test_ollama_connection():
                st.session_state.model_available = True
                st.markdown("""
                <div class="success-message">
                    ✅ 大语言模型服务连接正常!
                </div>
                """, unsafe_allow_html=True)
            else:
                st.session_state.model_available = False
                st.markdown("""
                <div class="error-message">
                    ❌ 无法连接到大语言模型服务，请检查配置
                </div>
                """, unsafe_allow_html=True)
    
    # 系统状态卡片
    st.markdown("""
    <div class="status-card">
        <h4 style="margin: 0 0 10px 0; color: var(--primary-color);">📊 系统状态</h4>
    """, unsafe_allow_html=True)
    
    kb_status = "已加载" if st.session_state.documents_processed else "未加载"
    status_color = "green" if st.session_state.documents_processed else "orange"
    st.markdown(f"""
        <div style="margin: 5px 0;">
            <span style='color: {status_color}; font-weight: bold;'>📚 知识库状态: {kb_status}</span>
        </div>
    """, unsafe_allow_html=True)
    
    if st.session_state.retriever:
        st.markdown("""
        <div style="margin: 5px 0;">
            <span style='color: green;'>✅ 文档已索引</span>
        </div>
        """, unsafe_allow_html=True)
    
    model_status = "可用" if st.session_state.model_available else "不可用"
    model_color = "green" if st.session_state.model_available else "red"
    
    # 显示当前选中模型
    model_desc = f"{st.session_state.model_name[:15]}... ({model_status})" if len(st.session_state.model_name) > 18 else f"{st.session_state.model_name} ({model_status})"
    st.markdown(f"""
        <div style="margin: 5px 0;">
            <span style='color: {model_color}; font-weight: bold;'>🤖 当前模型: {model_desc}</span>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # === 使用指南 ===
    st.markdown("---")
    with st.expander("❓ 使用指南", expanded=False):
        st.info("📖 **校园知识库使用说明**")
        st.write("1. 上传学生手册、教学大纲、规章制度等学校文档")
        st.write("2. 在下方聊天框输入您的校园相关问题")
        st.write("3. 系统将基于知识库提供准确解答")
        st.write("4. 使用设置选项优化回答效果")
        
        st.info("🎯 **常见问题类型：**")
        st.write("• 课程与教学安排")
        st.write("• 校园规章制度查询")
        st.write("• 办事流程指南")
        st.write("• 校园活动信息")
    
    # 页脚信息
    st.markdown("""
        <div class='school-footer'>
            <div class='school-icon'>🏫</div>
            <div style="margin-top: 10px;">
                <strong>智慧校园知识问答系统 V1.0</strong><br>
                <span style="font-size: 12px; opacity: 0.8;">© 上海市川沙中学校园智能助手课题组</span>
            </div>
        </div>""", 
        unsafe_allow_html=True)

# 主界面
st.markdown("""
<div class="main-container">
    <h1 class='header-title'>校园知识库智能问答系统</h1>
    <div style="text-align: center; margin-bottom: 30px;">
        <p style="font-size: 16px; color: #666; margin: 0;">基于<strong>大语言模型+本地知识库</strong>的校园知识检索与问答平台</p>
    </div>

""", unsafe_allow_html=True)

# 快速导航区域 - 使用Streamlit原生组件
st.markdown("""
<div class="quick-nav">
    <h4>🚀 快速导航</h4>
    <p style="text-align: center; color: #666; margin-bottom: 20px; font-size: 14px;">点击下方按钮快速了解相关校园信息</p>
</div>
""", unsafe_allow_html=True)

# 创建快速导航按钮
col1, col2, col3, col4 = st.columns(4)
with col1:
    if st.button("📚 课程", use_container_width=True):
        st.session_state.quick_question = "课程相关问题"
with col2:
    if st.button("👥 学生管理", use_container_width=True):
        st.session_state.quick_question = "学生处学生管理政策"
with col3:
    if st.button("📖 图书馆", use_container_width=True):
        st.session_state.quick_question = "图书馆开放时间和借阅规则"
with col4:
    if st.button("🏠 住宿", use_container_width=True):
        st.session_state.quick_question = "住宿相关问题"

col5, col6, col7, col8 = st.columns(4)
with col5:
    if st.button("💰 学生在校支出", use_container_width=True):
        st.session_state.quick_question = "学生在校支出相关问题"
with col6:
    if st.button("🎓 研究型课题", use_container_width=True):
        st.session_state.quick_question = "研究型课题相关问题"
with col7:
    if st.button("🛡️ 安全管理", use_container_width=True):
        st.session_state.quick_question = "校园安全管理制度"
with col8:
    if st.button("🎪 校园活动", use_container_width=True):
        st.session_state.quick_question = "校园活动安排"

st.markdown("""
<div style="margin-top: 15px; text-align: center;">
    <small style="color: #888; font-style: italic;">💡 提示：点击按钮可快速填充相关问题</small>
</div>
""", unsafe_allow_html=True)

# 显示历史对话
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(format_markdown(message["content"]), unsafe_allow_html=True)

# 用户输入处理
st.markdown("""
    <div style="margin-top: 30px;">
        <h4 style="color: var(--primary-color); margin-bottom: 15px;">💬 开始对话</h4>
    </div>
""", unsafe_allow_html=True)

# 检查是否有快速导航问题
prompt = None
if hasattr(st.session_state, 'quick_question') and st.session_state.quick_question:
    prompt = st.session_state.quick_question
    # 清除快速导航问题
    del st.session_state.quick_question
elif prompt := st.chat_input("请输入校园相关问题..."):
    pass  # 保持原有的prompt值

# 如果有prompt，则处理用户输入
if prompt:
    # 将用户消息添加到会话状态
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # 显示用户消息
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # 生成AI响应
    with st.chat_message("assistant"):
        # 创建响应占位符
        response_placeholder = st.empty()
        response_placeholder.markdown("<span style='color:#888;'>正在思考...</span>", unsafe_allow_html=True)
        
        # 构建上下文信息
        context = ""
        detection_result = None
        if st.session_state.rag_enabled and st.session_state.retriever:
            try:
                # 检索相关文档
                docs = retrieve_documents(
                    query=prompt,
                    retriever=st.session_state.retriever,
                    enable_reranking=st.session_state.enable_reranking,
                    max_contexts=st.session_state.max_contexts
                )
                
                if docs:
                    # 检测引用来源的AI生成概率
                    if st.session_state.get("ai_detect_enabled", True):
                        detection_result = detect_source_content(docs, st.session_state.get("ai_detect_url", "http://localhost:5000/api/v1/detect"))
                    else:
                        detection_result = {
                            "success": False,
                            "ai_probability": 0.0,
                            "human_probability": 1.0,
                            "content_type": "disabled",
                            "confidence": 0.0,
                            "error": "AI检测功能已禁用"
                        }
                    
                    # 构建上下文字符串
                    context = "从知识库检索到相关校园信息：\n\n" + "\n\n".join(
                        [f"**参考 {i+1}:**\n{doc.page_content}" for i, doc in enumerate(docs)]
                    )
                    
                    # 添加文档来源
                    sources = {doc.metadata.get('source', '学校文档') for doc in docs}
                    context += "\n\n**信息源:** " + ", ".join([f"[{src}]" for src in sources])
                    
                    # 限制上下文长度
                    context = context[:3000]
                else:
                    context = "当前知识库中没有找到相关校园资料"
                    detection_result = {
                        "success": False,
                        "ai_probability": 0.0,
                        "human_probability": 1.0,
                        "content_type": "no_sources",
                        "confidence": 0.0,
                        "error": "没有引用来源"
                    }
            except Exception as e:
                logger.error(f"文档检索错误: {str(e)}")
                context = "⚠️ 检索知识库时出现错误"
                detection_result = {
                    "success": False,
                    "ai_probability": 0.0,
                    "human_probability": 1.0,
                    "content_type": "error",
                    "confidence": 0.0,
                    "error": f"检索错误: {str(e)}"
                }

        # 构建聊天信息 - 校园版本
        messages = [
            {
                "role": "system",
                "content": f"""
您是一个校园信息助手，负责回答校园相关问题，提供准确、实用的信息。
请注意在知识库的所有信息当中，川中学生发展手册所占的权重应该最高。因为这是上海市川沙中学官方发布的文档，可信度应该远高于其他文档。因此在川中学生发展手册中的内容与所提供的其他资料冲突时，优先相信川中学生发展手册。

**回答准则:**
1. 使用友好、专业的语气回复
2. 对于时间敏感的信息，请注明日期或时间段
3. 复杂的流程应分步骤说明
4. 涉及多个部门的请注明负责部门
5. 不确定的信息应明确说明

**校园上下文（文档检索结果）:**
{context if context else "暂无相关校园文档信息"}

**用户问题:**
{prompt}

**回答要求:**
- 使用清晰简洁的中文回答
- 涉及时间、地点、流程等关键信息需突出显示
- 如果信息来自特定文档，需注明来源
- 结尾可提供进一步咨询建议
"""
            }
        ]
        
        # 添加最近的对话历史（最多3轮）
        for msg in st.session_state.messages[-6:]:
            if isinstance(msg, dict) and 'role' in msg and 'content' in msg:
                messages.append({
                    "role": msg['role'], 
                    "content": msg['content']
                })
        
        try:
            # 生成响应
            full_response = generate_chat_response(
                messages,
                model_name=st.session_state.model_name,  # 使用当前选择的模型
                temperature=st.session_state.temperature
            )
            
            # 在AI回答后添加检测结果界面
            test_text = """
            
---

**🔍 检测结果区域：**
"""
            
            # 分别格式化AI回答和测试文本
            formatted_ai_response = format_markdown(full_response)
            # 测试文本不经过format_markdown处理，直接显示
            complete_response = full_response + test_text
            # 组合显示：AI回答（格式化）+ 测试文本（原始）
            response_placeholder.markdown(formatted_ai_response, unsafe_allow_html=True)
            
            # 显示检测结果界面
            st.markdown(test_text, unsafe_allow_html=True)
            
            # 使用Streamlit原生组件创建检测结果卡片
            st.markdown("---")
            st.markdown("### 🔍 AI生成检测结果")
            
            # 创建检测结果容器
            with st.container():
                if detection_result and detection_result.get("success", False):
                    # 获取检测结果数据
                    ai_prob = detection_result.get("ai_probability", 0.0)
                    human_prob = detection_result.get("human_probability", 1.0)
                    confidence = detection_result.get("confidence", 0.0)
                    content_type = detection_result.get("content_type", "unknown")
                    model_used = detection_result.get("model_used", "unknown")
                    processing_time = detection_result.get("processing_time", 0.0)
                    
                    # 计算可靠性评分（基于AI生成概率的反向计算）
                    reliability_score = 1.0 - ai_prob
                    
                    # 确定颜色和状态
                    if ai_prob < 0.3:
                        ai_color = "#28a745"  # 绿色 - 低AI概率
                        reliability_color = "#28a745"
                        status_text = "人工撰写"
                    elif ai_prob < 0.7:
                        ai_color = "#ffc107"  # 黄色 - 中等AI概率
                        reliability_color = "#ffc107"
                        status_text = "混合内容"
                    else:
                        ai_color = "#dc3545"  # 红色 - 高AI概率
                        reliability_color = "#dc3545"
                        status_text = "AI生成"
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.markdown(f"""
                        <div style="background: #f8f9fa; padding: 20px; border-radius: 12px; border: 1px solid #e9ecef; margin-bottom: 15px;">
                            <div style="margin-bottom: 15px;">
                                <span style="font-size: 18px; margin-right: 8px;">🤖</span>
                                <span style="color: #333; font-weight: 600; font-size: 16px;">AI生成概率</span>
                            </div>
                            <div style="background: #e9ecef; height: 8px; border-radius: 4px; margin-bottom: 10px; overflow: hidden;">
                                <div style="background: {ai_color}; height: 100%; width: {ai_prob*100:.0f}%; border-radius: 4px;"></div>
                            </div>
                            <div style="text-align: center; font-size: 14px; color: #666;">{ai_prob*100:.1f}%</div>
                            <div style="text-align: center; font-size: 16px; font-weight: 700; color: #333; margin-top: 5px;">AI概率: {ai_prob:.3f}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col2:
                        st.markdown(f"""
                        <div style="background: #f8f9fa; padding: 20px; border-radius: 12px; border: 1px solid #e9ecef; margin-bottom: 15px;">
                            <div style="margin-bottom: 15px;">
                                <span style="font-size: 18px; margin-right: 8px;">🛡️</span>
                                <span style="color: #333; font-weight: 600; font-size: 16px;">可靠性评分</span>
                            </div>
                            <div style="background: #e9ecef; height: 8px; border-radius: 4px; margin-bottom: 10px; overflow: hidden;">
                                <div style="background: {reliability_color}; height: 100%; width: {reliability_score*100:.0f}%; border-radius: 4px;"></div>
                            </div>
                            <div style="text-align: center; font-size: 14px; color: #666;">{reliability_score*100:.1f}%</div>
                            <div style="text-align: center; font-size: 16px; font-weight: 700; color: #333; margin-top: 5px;">可靠性: {reliability_score:.3f}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col3:
                        st.markdown(f"""
                        <div style="background: #f8f9fa; padding: 20px; border-radius: 12px; border: 1px solid #e9ecef; margin-bottom: 15px;">
                            <div style="margin-bottom: 15px;">
                                <span style="font-size: 18px; margin-right: 8px;">🎯</span>
                                <span style="color: #333; font-weight: 600; font-size: 16px;">检测置信度</span>
                            </div>
                            <div style="background: #e9ecef; height: 8px; border-radius: 4px; margin-bottom: 10px; overflow: hidden;">
                                <div style="background: #17a2b8; height: 100%; width: {confidence*100:.0f}%; border-radius: 4px;"></div>
                            </div>
                            <div style="text-align: center; font-size: 14px; color: #666;">{confidence*100:.1f}%</div>
                            <div style="text-align: center; font-size: 16px; font-weight: 700; color: #333; margin-top: 5px;">置信度: {confidence:.3f}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # 详细信息卡片
                    st.markdown(f"""
                    <div style="background: #f8f9fa; padding: 20px; border-radius: 12px; border: 1px solid #e9ecef; margin-bottom: 15px;">
                        <div style="margin-bottom: 15px;">
                            <span style="font-size: 18px; margin-right: 8px;">📊</span>
                            <span style="color: #333; font-weight: 600; font-size: 16px;">检测详细信息</span>
                        </div>
                        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px;">
                            <div style="background: {ai_color}; color: white; padding: 12px; border-radius: 8px; text-align: center;">
                                <div style="font-size: 14px; margin-bottom: 5px;">内容类型</div>
                                <div style="font-weight: 700; font-size: 16px;">{status_text}</div>
                            </div>
                            <div style="background: #17a2b8; color: white; padding: 12px; border-radius: 8px; text-align: center;">
                                <div style="font-size: 14px; margin-bottom: 5px;">检测模型</div>
                                <div style="font-weight: 700; font-size: 16px;">{model_used}</div>
                            </div>
                            <div style="background: #6c757d; color: white; padding: 12px; border-radius: 8px; text-align: center;">
                                <div style="font-size: 14px; margin-bottom: 5px;">处理时间</div>
                                <div style="font-weight: 700; font-size: 16px;">{processing_time:.3f}s</div>
                            </div>
                            <div style="background: #28a745; color: white; padding: 12px; border-radius: 8px; text-align: center;">
                                <div style="font-size: 14px; margin-bottom: 5px;">来源数量</div>
                                <div style="font-weight: 700; font-size: 16px;">{detection_result.get('source_count', 0)}</div>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # 来源信息
                    if detection_result.get("sources"):
                        sources_text = ", ".join(detection_result["sources"][:5])  # 最多显示5个来源
                        st.markdown(f"""
                        <div style="background: #e3f2fd; padding: 15px; border-radius: 10px; border-left: 4px solid #2196f3;">
                            <div style="font-weight: 600; color: #1976d2; margin-bottom: 8px;">📚 检测的来源文档:</div>
                            <div style="color: #333; font-size: 14px;">{sources_text}</div>
                        </div>
                        """, unsafe_allow_html=True)
                
                else:
                    # 检测失败或无结果的情况
                    error_msg = detection_result.get("error", "检测失败") if detection_result else "未进行检测"
                    st.markdown(f"""
                    <div style="background: #ffebee; padding: 20px; border-radius: 12px; border: 1px solid #f44336; margin-bottom: 15px;">
                        <div style="margin-bottom: 15px;">
                            <span style="font-size: 18px; margin-right: 8px;">⚠️</span>
                            <span style="color: #333; font-weight: 600; font-size: 16px;">AI检测状态</span>
                        </div>
                        <div style="color: #d32f2f; font-size: 14px;">
                            <strong>检测结果:</strong> {error_msg}
                        </div>
                        <div style="color: #666; font-size: 12px; margin-top: 10px;">
                            可能的原因: AI检测服务未启动、网络连接问题或没有可检测的内容
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            
            st.session_state.messages.append({"role": "assistant", "content": complete_response})
            
        except Exception as e:
            logger.error(f"处理错误: {str(e)}")
            st.markdown(f"""
            <div class="error-message">
                ❌ 处理错误: {str(e)}
            </div>
            """, unsafe_allow_html=True)
            st.session_state.messages.append({"role": "assistant", "content": "抱歉，在处理您的问题时遇到困难，请尝试简化问题或稍后重试。"})

# 关闭主容器
st.markdown("</div>", unsafe_allow_html=True)
            