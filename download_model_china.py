"""
使用国内镜像源下载ChromaDB模型的脚本
"""
import os
import urllib.request
import tarfile
from pathlib import Path
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_model_with_mirror():
    """
    使用国内镜像源下载模型
    """
    # 创建模型缓存目录
    cache_dir = Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2"
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # 国内镜像源URL（如果有的话）
    mirror_urls = [
        "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz",
        # 如果有国内镜像，可以添加在这里
    ]
    
    model_file = cache_dir / "onnx.tar.gz"
    
    # 尝试从不同源下载
    for i, url in enumerate(mirror_urls):
        try:
            logger.info(f"尝试从源 {i+1} 下载: {url}")
            urllib.request.urlretrieve(url, model_file, reporthook=progress_hook)
            logger.info("模型下载完成")
            
            # 验证文件完整性
            if model_file.exists() and model_file.stat().st_size > 0:
                # 解压模型文件
                logger.info("正在解压模型文件...")
                with tarfile.open(model_file, "r:gz") as tar:
                    tar.extractall(path=cache_dir)
                logger.info("模型解压完成")
                return True
            else:
                logger.warning(f"从源 {i+1} 下载的文件无效")
        except Exception as e:
            logger.error(f"从源 {i+1} 下载失败: {str(e)}")
            continue
    
    logger.error("所有源都下载失败")
    return False

def progress_hook(block_num, block_size, total_size):
    """
    下载进度回调函数
    """
    if total_size > 0:
        percent = min(100, (block_num * block_size * 100) // total_size)
        print(f"\r下载进度: {percent}%", end="", flush=True)
    else:
        downloaded = block_num * block_size
        print(f"\r已下载: {downloaded / (1024*1024):.2f} MB", end="", flush=True)

if __name__ == "__main__":
    success = download_model_with_mirror()
    if success:
        logger.info("模型下载和配置成功完成")
        print("\n请重新启动您的应用程序")
    else:
        logger.error("模型下载和配置失败")
        print("\n请尝试手动下载模型文件")