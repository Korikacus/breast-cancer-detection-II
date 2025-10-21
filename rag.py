import ollama
import chromadb
from chromadb.utils import embedding_functions
import logging
import os

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGProcessor:
    def __init__(self, model_name="deepseek-r1:1.5b", ollama_host=None):
        """
        初始化RAG处理器
        
        Args:
            model_name (str): Ollama模型名称，默认为deepseek-r1:1.5b
            ollama_host (str): Ollama服务地址，默认为None（使用默认地址）
        """
        self.model_name = model_name
        self.ollama_host = ollama_host or os.environ.get('OLLAMA_HOST', 'http://localhost:11434')
        
        try:
            logger.info("正在初始化ChromaDB客户端...")
            # 使用新的ChromaDB客户端配置方式
            self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
            logger.info("ChromaDB客户端初始化完成")
            
            logger.info("正在创建或获取集合...")
            # 创建或获取集合
            self.collection = self.chroma_client.get_or_create_collection(name="breast_cancer_docs")
            logger.info("集合创建或获取完成")
            
            # 测试Ollama连接
            logger.info("正在测试Ollama连接...")
            if self.ollama_host:
                ollama.Client(host=self.ollama_host).list()
            else:
                ollama.list()
            logger.info("Ollama连接测试成功")
        except Exception as e:
            logger.error(f"初始化RAG处理器时出错: {str(e)}", exc_info=True)
            raise e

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
        将文档添加到向量数据库中
        
        Args:
            documents (list): 文档列表，每个文档应包含'id'和'text'键
        """
        try:
            logger.info(f"正在添加 {len(documents)} 个文档到向量数据库")
            ids = [doc['id'] for doc in documents]
            texts = [doc['text'] for doc in documents]
            
            # 添加到向量数据库
            logger.info("正在将文档添加到向量数据库...")
            self.collection.add(
                ids=ids,
                documents=texts
            )
            logger.info(f"成功添加 {len(documents)} 个文档到向量数据库")
        except Exception as e:
            logger.error(f"添加文档时出错: {str(e)}", exc_info=True)
            raise e
        
    def get_all_documents(self):
        """
        获取所有文档
        
        Returns:
            list: 文档列表
        """
        try:
            # 获取所有文档
            results = self.collection.get()
            
            # 将结果转换为文档列表
            documents = []
            for i in range(len(results['ids'])):
                documents.append({
                    'id': results['ids'][i],
                    'text': results['documents'][i]
                })
            
            return documents
        except Exception as e:
            logging.error(f"获取文档时出错: {str(e)}")
            return []

    def delete_document(self, doc_id):
        """
        删除文档
        
        Args:
            doc_id (str): 文档ID
        """
        try:
            self.collection.delete(ids=[doc_id])
            logging.info(f"文档 {doc_id} 已删除")
        except Exception as e:
            logging.error(f"删除文档 {doc_id} 时出错: {str(e)}")
            raise

    def query(self, question, n_results=3):
        """
        根据问题检索相关文档并生成回答
        
        Args:
            question (str): 用户的问题
            n_results (int): 返回的结果数量
            
        Returns:
            dict: 包含回答和相关文档的字典
        """
        try:
            logger.info(f"开始处理查询: {question}")
            
            # 搜索相关文档
            logger.info("正在搜索相关文档...")
            results = self.collection.query(
                query_texts=[question],
                n_results=n_results
            )
            logger.info(f"搜索完成，找到 {len(results['documents'][0])} 个相关文档")

            # 构造提示词
            context = "\n\n".join(results['documents'][0])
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
                'related_documents': results['documents'][0],
                'distances': results['distances'][0] if 'distances' in results else []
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

# 初始化RAG处理器
rag_processor = None
try:
    logger.info("正在初始化RAG处理器...")
    rag_processor = RAGProcessor()
    logger.info("RAG处理器初始化成功")
except Exception as e:
    logger.error(f"初始化RAG处理器失败: {str(e)}", exc_info=True)

# 加载乳腺癌相关文档（这里只是示例，实际应用中可以从文件或其他来源加载）
def load_sample_documents():
    """
    加载示例文档到向量数据库
    """
    # 检查处理器是否初始化成功
    if rag_processor is None:
        logger.error("RAG处理器未初始化，无法加载文档")
        return
        
    sample_docs = [
        {
            "id": "doc1",
            "text": "乳腺癌是女性最常见的癌症之一。早期发现和治疗可以显著提高生存率。常见症状包括乳房肿块、乳房形状改变、乳头溢液等。"
        },
        {
            "id": "doc2", 
            "text": "乳腺癌的风险因素包括年龄增长、家族遗传史、基因突变（如BRCA1和BRCA2）、激素水平变化、生活方式因素等。"
        },
        {
            "id": "doc3",
            "text": "乳腺癌筛查方法包括乳房X线摄影（钼靶）、超声波检查、磁共振成像（MRI）和临床体检。建议40岁以上的女性定期进行筛查。"
        },
        {
            "id": "doc4",
            "text": "乳腺癌治疗方法包括手术切除、放射治疗、化学治疗、激素治疗和靶向治疗。治疗方案通常根据癌症分期和患者情况个性化制定。"
        },
        {
            "id": "doc5",
            "text": "乳腺癌预防措施包括维持健康体重、规律运动、限制酒精摄入、母乳喂养、避免长期激素替代疗法等。"
        }
    ]
    
    try:
        logger.info("正在加载示例文档...")
        rag_processor.add_documents(sample_docs)
        logger.info("示例文档加载完成")
    except Exception as e:
        logger.error(f"加载示例文档失败: {str(e)}", exc_info=True)

# 应用启动时加载文档
logger.info("开始加载示例文档...")
load_sample_documents()
logger.info("示例文档加载过程结束")