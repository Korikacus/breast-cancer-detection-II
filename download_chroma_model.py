"""
用于预先下载ChromaDB嵌入模型的脚本
"""
import os
import urllib.request
import tarfile
from pathlib import Path
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_chroma_model():
    """
    下载并解压ChromaDB所需的嵌入模型
    """
    # 创建模型缓存目录
    cache_dir = Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2"
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    model_url = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
    model_file = cache_dir / "onnx.tar.gz"
    
    try:
        logger.info("开始下载ChromaDB嵌入模型...")
        if not model_file.exists():
            logger.info(f"正在下载模型到 {model_file}")
            urllib.request.urlretrieve(model_url, model_file, reporthook=progress_hook)
            logger.info("模型下载完成")
        else:
            logger.info("模型文件已存在，跳过下载")
        
        # 解压模型文件
        logger.info("正在解压模型文件...")
        with tarfile.open(model_file, "r:gz") as tar:
            tar.extractall(path=cache_dir)
        logger.info("模型解压完成")
        
        logger.info("ChromaDB嵌入模型准备完成")
        return True
    except Exception as e:
        logger.error(f"下载或解压模型时出错: {str(e)}")
        return False

def progress_hook(block_num, block_size, total_size):
    """
    下载进度回调函数
    """
    percent = min(100, (block_num * block_size * 100) // total_size)
    print(f"\r下载进度: {percent}%", end="", flush=True)

if __name__ == "__main__":
    success = download_chroma_model()
    if success:
        logger.info("模型下载和配置成功完成")
    else:
        logger.error("模型下载和配置失败")