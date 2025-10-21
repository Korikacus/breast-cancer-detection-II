import ollama
import logging
import os

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGProcessor:
    def __init__(self, model_name="deepseek-r1:1.5b", ollama_host=None):
        """
        初始化RAG处理器（纯离线模式）
        
        Args:
            model_name (str): Ollama模型名称，默认为deepseek-r1:1.5b
            ollama_host (str): Ollama服务地址，默认为None（使用默认地址）
        """
        self.model_name = model_name
        self.ollama_host = ollama_host or os.environ.get('OLLAMA_HOST', 'http://localhost:11434')
        self.documents = []  # 用于存储文档的简单列表
        
        try:
            # 测试Ollama连接
            logger.info("正在测试Ollama连接...")
            if self.ollama_host:
                ollama.Client(host=self.ollama_host).list()
            else:
                ollama.list()
            logger.info("Ollama连接测试成功")
            self.ollama_available = True
        except Exception as e:
            logger.error(f"Ollama连接测试失败: {str(e)}")
            self.ollama_available = False

    def simple_text_similarity(self, text1, text2):
        """
        简单的文本相似度计算（基于关键词匹配）
        """
        # 转换为小写并分割为词汇
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        # 计算交集和并集
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        # 返回Jaccard相似度
        if len(union) == 0:
            return 0
        return len(intersection) / len(union)

    def add_documents(self, documents):
        """
        将文档添加到文档列表中
        
        Args:
            documents (list): 文档列表，每个文档应包含'id'和'text'键
        """
        try:
            logger.info(f"正在添加 {len(documents)} 个文档")
            self.documents.extend(documents)
            logger.info(f"成功添加 {len(documents)} 个文档")
        except Exception as e:
            logger.error(f"添加文档时出错: {str(e)}", exc_info=True)
            raise e
        
    def query(self, question, n_results=3):
        """
        根据问题检索相关文档并生成回答
        
        Args:
            question (str): 用户的问题
            n_results (int): 返回的结果数量
            
        Returns:
            dict: 包含回答和相关文档的字典
        """
        if not self.ollama_available:
            return {
                'answer': "抱歉，Ollama服务不可用，无法处理您的请求。",
                'related_documents': [],
                'distances': []
            }
        
        try:
            logger.info(f"开始处理查询: {question}")
            
            if len(self.documents) == 0:
                logger.warning("没有文档，直接调用模型")
                # 如果没有文档，直接调用模型
                if self.ollama_host:
                    client = ollama.Client(host=self.ollama_host)
                    response = client.chat(
                        model=self.model_name,
                        messages=[
                            {
                                'role': 'user',
                                'content': question,
                            },
                        ]
                    )
                else:
                    response = ollama.chat(
                        model=self.model_name,
                        messages=[
                            {
                                'role': 'user',
                                'content': question,
                            },
                        ]
                    )
                return {
                    'answer': response['message']['content'],
                    'related_documents': [],
                    'distances': []
                }
            
            # 计算简单相似度
            similarities = []
            for doc in self.documents:
                similarity = self.simple_text_similarity(question, doc['text'])
                similarities.append((similarity, doc['text']))
            
            # 按相似度排序并获取前n个结果
            similarities.sort(reverse=True)
            top_results = similarities[:min(n_results, len(similarities))]
            
            # 构造提示词
            context = "\n\n".join([doc_text for _, doc_text in top_results])
            prompt = f"""使用以下上下文信息回答问题。如果你不确定答案，请说你不知道。

上下文信息:
{context}

问题: {question}

回答:"""
            
            logger.info(f"向模型发送提示: {prompt[:100]}...")  # 只记录前100个字符
            
            # 调用Ollama模型
            logger.info("正在调用Ollama模型...")
            if self.ollama_host:
                client = ollama.Client(host=self.ollama_host)
                response = client.chat(
                    model=self.model_name,
                    messages=[
                        {
                            'role': 'user',
                            'content': prompt,
                        },
                    ]
                )
            else:
                response = ollama.chat(
                    model=self.model_name,
                    messages=[
                        {
                            'role': 'user',
                            'content': prompt,
                        },
                    ]
                )
            logger.info("Ollama模型调用完成")
            
            return {
                'answer': response['message']['content'],
                'related_documents': [doc_text for _, doc_text in top_results],
                'distances': [sim for sim, _ in top_results]  # 使用相似度作为"距离"
            }
        except Exception as e:
            logger.error(f"查询时出错: {str(e)}", exc_info=True)
            # 出错时尝试直接调用模型
            try:
                logger.info("尝试直接调用模型作为备用方案...")
                if self.ollama_host:
                    client = ollama.Client(host=self.ollama_host)
                    response = client.chat(
                        model=self.model_name,
                        messages=[
                            {
                                'role': 'user',
                                'content': question,
                            },
                        ]
                    )
                else:
                    response = ollama.chat(
                        model=self.model_name,
                        messages=[
                            {
                                'role': 'user',
                                'content': question,
                        },
                        ]
                    )
                logger.info("备用方案调用完成")
                return {
                    'answer': response['message']['content'],
                    'related_documents': [],
                    'distances': []
                }
            except Exception as fallback_error:
                logger.error(f"备用查询也失败了: {str(fallback_error)}", exc_info=True)
                raise Exception(f"查询失败: {str(e)}")