"""
使用国内镜像下载ChromaDB模型的脚本
"""
import os
import requests
from pathlib import Path
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_with_progress(url, filename):
    """
    带进度显示的文件下载函数
    """
    try:
        logger.info(f"开始下载: {url}")
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded_size = 0
        
        with open(filename, 'wb') as file:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    file.write(chunk)
                    downloaded_size += len(chunk)
                    if total_size > 0:
                        percent = (downloaded_size / total_size) * 100
                        print(f"\r下载进度: {percent:.1f}%", end="", flush=True)
        
        print()  # 换行
        logger.info("下载完成")
        return True
    except Exception as e:
        logger.error(f"下载失败: {str(e)}")
        return False

def download_chroma_model_china():
    """
    使用国内镜像下载ChromaDB模型
    """
    # 创建模型缓存目录
    cache_dir = Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2"
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    model_file = cache_dir / "onnx.tar.gz"
    
    # 尝试使用国内镜像下载
    mirror_urls = [
        "https://hf-mirror.com/datasets/chroma/onnx_models/resolve/main/all-MiniLM-L6-v2/onnx.tar.gz",
        "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz",  # 官方源
    ]
    
    # 尝试从不同源下载
    for i, url in enumerate(mirror_urls):
        try:
            logger.info(f"尝试从源 {i+1} 下载模型...")
            if download_with_progress(url, model_file):
                # 验证文件
                if model_file.exists() and model_file.stat().st_size > 0:
                    logger.info("模型文件下载成功")
                    return model_file
                else:
                    logger.warning(f"从源 {i+1} 下载的文件无效")
            else:
                logger.warning(f"从源 {i+1} 下载失败")
        except Exception as e:
            logger.error(f"从源 {i+1} 下载时出错: {str(e)}")
            continue
    
    logger.error("所有源都下载失败")
    return None

def extract_model(model_file):
    """
    解压模型文件
    """
    try:
        import tarfile
        logger.info("正在解压模型文件...")
        cache_dir = model_file.parent
        with tarfile.open(model_file, "r:gz") as tar:
            tar.extractall(path=cache_dir)
        logger.info("模型文件解压完成")
        return True
    except Exception as e:
        logger.error(f"解压模型文件时出错: {str(e)}")
        return False

if __name__ == "__main__":
    logger.info("开始下载ChromaDB嵌入模型...")
    model_file = download_chroma_model_china()
    
    if model_file:
        if extract_model(model_file):
            logger.info("模型下载和配置成功完成！")
            print("\n模型已成功下载并解压到以下目录:")
            print(f"{model_file.parent}")
            print("\n现在您可以重新启动应用程序了。")
        else:
            logger.error("模型解压失败")
    else:
        logger.error("模型下载失败")
        print("\n请尝试以下方法:")
        print("1. 检查网络连接")
        print("2. 手动下载模型文件并放置到正确目录")
        print("3. 使用离线模式运行应用程序")