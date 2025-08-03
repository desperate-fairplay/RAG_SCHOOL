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
            --primary-color: #3498db;   /* 校园蓝 */
            --secondary-color: #2ecc71; /* 校园绿 */
            --accent-color: #f39c12;   /* 校园橙 */
            --warning-color: #e74c3c;
            --danger-color: #c0392b;
        }
        
        .stApp { 
            background-color: #f8f9fa; 
            background: linear-gradient(135deg, #eaf7ff 0%, #f0faf0 100%);
            font-family: 'Microsoft YaHei', sans-serif;
        }
        .header-title {
            color: #2c3e50;
            text-align: center;
            padding: 15px 0;
            margin-bottom: 20px;
            border-bottom: 2px solid var(--primary-color);
            text-shadow: 1px 1px 2px rgba(0,0,0,0.1);
            background: linear-gradient(to right, var(--primary-color), var(--secondary-color));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .stChatMessage { 
            border-radius: 15px; 
            padding: 15px; 
            margin: 12px 0;
            box-shadow: 0 4px 10px rgba(0,0,0,0.08);
            max-width: 90%;
        }
        .stChatMessage.user { 
            background: linear-gradient(to right, #e1f0fa, #c5e5ff);
            border-left: 4px solid var(--primary-color);
            margin-left: 10%;
        }
        .stChatMessage.assistant { 
            background: linear-gradient(to right, #e8f5e9, #d4f0e0);
            border-left: 4px solid var(--secondary-color);
            margin-right: 10%;
        }
        .stButton>button { 
            background: linear-gradient(to bottom, var(--primary-color), #2980b9);
            color: white;
            font-weight: bold;
            border-radius: 10px;
            padding: 8px 20px;
            border: none;
            box-shadow: 0 3px 6px rgba(0,0,0,0.1);
            transition: all 0.3s;
        }
        .stButton>button:hover {
            transform: translateY(-3px);
            box-shadow: 0 6px 12px rgba(0,0,0,0.15);
            background: linear-gradient(to bottom, #3498db, #2980b9);
        }
        .sidebar .block-container {
            padding-top: 15px;
            padding-right: 15px;
        }
        .stSidebar {
            background: linear-gradient(to bottom, #eaf2f8, #d9edf7);
            box-shadow: 2px 0 10px rgba(0,0,0,0.05);
            border-right: 1px solid #3498db;
        }
        .campus-note {
            padding: 12px 15px;
            margin: 15px 0;
            border-radius: 8px;
            background-color: #fffdea;
            font-size: 15px;
            border-left: 4px solid var(--accent-color);
            box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        }
        .source-badge {
            padding: 4px 8px;
            background-color: #e1f0fa;
            border-radius: 14px;
            font-size: 13px;
            display: inline-block;
            margin: 5px 5px 0 0;
            border: 1px solid #3498db;
        }
        .school-highlight {
            background-color: #fef9e7;
            padding: 2px 5px;
            border-radius: 4px;
            font-weight: bold;
            color: var(--accent-color);
        }
        .school-banner {
            width: 100%;
            background: linear-gradient(to right, var(--primary-color), var(--secondary-color));
            color: white;
            padding: 15px;
            text-align: center;
            font-size: 18px;
            font-weight: bold;
            border-radius: 8px;
            margin-bottom: 20px;
        }
        .school-icon {
            font-size: 24px;
            margin-right: 10px;
            vertical-align: middle;
        }
        .school-footer {
            text-align: center;
            font-size: 13px;
            color: #7f8c8d;
            padding: 15px 0;
            margin-top: 20px;
            border-top: 1px solid #ecf0f1;
        }
        @media (max-width: 768px) {
            .stChatMessage.user, .stChatMessage.assistant {
                max-width: 95%;
                margin-left: 5%;
                margin-right: 5%;
            }
        }
        .gpu-warning {
            background-color: #fee;
            border-radius: 5px;
            padding: 12px;
            margin: 10px 0;
            font-weight: bold;
            border: 1px solid #f39c12;
        }
        .department-label {
            background-color: #e8f4fc;
            padding: 3px 8px;
            border-radius: 12px;
            font-size: 12px;
            color: #2c3e50;
            display: inline-block;
            margin-right: 8px;
        }
    </style>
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
    
    # 添加来源标识
    source_pattern = re.compile(r'来源[：:]\s*(.+?)\s*\n')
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
    # 校园图片
    st.subheader("🏫 校园知识库系统")
    st.markdown("上传学校文档构建专属知识库")

    # 上传文件区域
    uploaded_files = st.file_uploader(
        "上传校园文档 (PDF/DOCX/TXT)",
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
                        st.success("校园知识库构建完成! 📚")
                    else:
                        logger.warning("测试查询未返回结果")
                        st.warning("知识库构建完成但未找到相关文档")
                else:
                    error_msg = "向量库创建失败"
                    logger.error(error_msg)
                    st.error(error_msg)
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                logger.error(f"文件处理出错: {str(e)}\n{tb}")
                st.error(f"文档处理错误: {str(e)}")
    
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
    st.session_state.max_contexts = st.slider("参考文档数量", 1, 50, 6,
                                           help="回答参考的来源文档数量")
    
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
                st.success("✅ 大语言模型服务连接正常!")
            else:
                st.session_state.model_available = False
                st.error("无法连接到大语言模型服务，请检查配置")
    
    kb_status = "已加载" if st.session_state.documents_processed else "未加载"
    status_color = "green" if st.session_state.documents_processed else "orange"
    st.markdown(f"<span style='color: {status_color}; font-weight: bold;'>知识库状态: {kb_status}</span>", 
                unsafe_allow_html=True)
    
    if st.session_state.retriever:
        st.markdown(f"<span style='color: green;'>文档已索引</span>", unsafe_allow_html=True)
        
    # st.markdown(f"<span style='color: {'green' if reranker else 'orange'};'>神经重排: {'启用' if reranker and st.session_state.enable_reranking else '未启用'}</span>", 
    #             unsafe_allow_html=True)
    
    model_status = "可用" if st.session_state.model_available else "不可用"
    model_color = "green" if st.session_state.model_available else "red"
    
    # 显示当前选中模型
    model_desc = f"{st.session_state.model_name[:15]}... ({model_status})" if len(st.session_state.model_name) > 18 else f"{st.session_state.model_name} ({model_status})"
    st.markdown(f"<span style='color: {model_color}; font-weight: bold;'>当前模型: {model_desc}</span>", 
                unsafe_allow_html=True)
    
    # === 使用指南 ===
    st.markdown("---")
    with st.expander("❓ 使用指南"):
        st.info("""
        **校园知识库使用说明：**
        1. 上传学生手册、教学大纲、规章制度等学校文档
        2. 在下方聊天框输入您的校园相关问题
        3. 系统将基于知识库提供准确解答
        4. 使用设置选项优化回答效果
        
        **常见问题类型：**
        - 课程与教学安排
        - 校园规章制度查询
        - 办事流程指南
        - 校园活动信息
        """)
    
    # 页脚信息
    st.markdown("""
        <div class='school-footer'>
        <span class='school-icon'>🏫</span> 智慧校园知识问答系统 V1.0<br>
        © 上海市川沙中学校园智能助手课题组
        </div>""", 
        unsafe_allow_html=True)

# 主界面
st.markdown("<h1 class='header-title'>校园知识库智能问答系统</h1>", unsafe_allow_html=True)
st.caption("基于_大语言模型+本地知识库_的校园知识检索与问答平台 | 提供准确便捷的校园信息服务")

# 添加校园部门指示
st.markdown("""
<div style="margin: 10px 0; padding: 15px; background: #e8f4fc; border-radius: 10px;">
    <strong>快速导航:</strong> 
    <span class="department-label">教务处</span>
    <span class="department-label">学生处</span>
    <span class="department-label">图书馆</span>
    <span class="department-label">后勤服务</span>
    <span class="department-label">财务处</span>
</div>
""", unsafe_allow_html=True)

# 显示历史对话
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(format_markdown(message["content"]), unsafe_allow_html=True)

# 用户输入处理
if prompt := st.chat_input("请输入校园相关问题..."):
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
            except Exception as e:
                logger.error(f"文档检索错误: {str(e)}")
                context = "⚠️ 检索知识库时出现错误"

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
            
            # 格式化并显示响应
            formatted_response = format_markdown(full_response)
            response_placeholder.markdown(formatted_response, unsafe_allow_html=True)
            st.session_state.messages.append({"role": "assistant", "content": full_response})
            
        except Exception as e:
            logger.error(f"处理错误: {str(e)}")
            st.error(f"处理错误: {str(e)}")
            st.session_state.messages.append({"role": "assistant", "content": "抱歉，在处理您的问题时遇到困难，请尝试简化问题或稍后重试。"})
            