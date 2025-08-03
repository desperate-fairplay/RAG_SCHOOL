import os
from huggingface_hub import snapshot_download
 
# download_path = "/"
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
# snapshot_download(repo_id="cross-encoder/ms-marco-MiniLM-L-6-v2", local_dir=download_path)


os.system('huggingface-cli download --repo-type model cross-encoder/ms-marco-MiniLM-L-6-v2 --local-dir C:/Users/myxrr/Desktop/DeepSeek-RAG/DeepSeek-RAG/cross-encoder/ms-marco-MiniLM-L-6-v2' )

# os.system('huggingface-cli download --repo-type dataset --resume-download HF上的数据集名称 --local-dir 本地存放路径')