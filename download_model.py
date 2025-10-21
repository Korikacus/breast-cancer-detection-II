"""
用于预先下载嵌入模型的脚本
"""
import os
from sentence_transformers import SentenceTransformer
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_model():
    """
    下载并缓存嵌入模型
    """
    try:
        logger.info("开始下载嵌入模型...")
        model = SentenceTransformer('shaw/dmeta-embedding-zh', 
                                  cache_folder='./model_cache',
                                  trust_remote_code=True)
        logger.info("嵌入模型下载完成")
        return model
    except Exception as e:
        logger.error(f"下载模型时出错: {str(e)}")
        return None

if __name__ == "__main__":
    model = download_model()
    if model:
        logger.info("模型已成功下载并缓存")
    else:
        logger.error("模型下载失败")