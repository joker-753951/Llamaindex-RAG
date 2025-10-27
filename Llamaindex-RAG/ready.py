#!/usr/bin/env python3
"""
完全基于现有项目结构的RAG系统
严格使用项目内的xiaobu-embedding-v2模型和knowledge目录下的文件
"""

import os
import sys
import logging
import time

# 性能优化设置
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 项目路径 - 严格基于您的实际结构
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def embedding(chunks):
    """严格使用项目内的xiaobu-embedding-v2模型"""
    try:
        from sentence_transformers import SentenceTransformer
        
        # 使用项目内的本地模型 - 绝对路径确保准确
        model_path = os.path.join(project_root, "xiaobu-embedding-v2")
        logger.info(f"加载本地嵌入模型: {model_path}")
        
        start_time = time.time()
        model = SentenceTransformer(model_path)
        load_time = time.time() - start_time
        
        logger.info(f"模型加载耗时: {load_time:.2f}秒")
        
        # 生成嵌入
        encode_start = time.time()
        embeddings = model.encode(chunks, normalize_embeddings=True)
        encode_time = time.time() - encode_start
        
        logger.info(f"嵌入生成完成: {len(chunks)}个文本 -> {embeddings.shape}, 耗时: {encode_time:.2f}秒")
        
        return embeddings
        
    except Exception as e:
        logger.error(f"本地模型加载失败: {e}")
        raise

def extract_text_from_pdf(pdf_path):
    """PDF文本提取 - 使用您knowledge目录下的实际文件"""
    try:
        import fitz
        
        # 确保使用正确的相对路径
        if not os.path.isabs(pdf_path):
            pdf_path = os.path.join(project_root, pdf_path)
            
        logger.info(f"提取PDF: {pdf_path}")
        
        # 检查文件是否存在
        if not os.path.exists(pdf_path):
            logger.error(f"PDF文件不存在: {pdf_path}")
            return ""
            
        doc = fitz.open(pdf_path)
        text = ""
        
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text += page.get_text()
        
        text = text.replace("\n", "")
        doc.close()
        logger.info(f"PDF提取完成: {len(text)} 字符")
        return text
        
    except Exception as e:
        logger.error(f"PDF提取失败: {e}")
        return ""

def split_text_by_sentences(source_text: str, sentences_per_chunk: int = 3, overlap: int = 1):
    """文本分割"""
    import re
    
    logger.info(f"开始文本分割: {len(source_text)} 字符")
    
    sentences = re.split('(?<=[。！？])\s*', source_text)
    sentences = [sentence.strip() for sentence in sentences if sentence.strip() != '']
    
    if not sentences:
        return []
    
    chunks = []
    i = 0
    while i < len(sentences):
        end = min(i + sentences_per_chunk, len(sentences))
        chunk = ' '.join(sentences[i:end])
        
        if overlap > 0 and i > 1:
            overlap_start = max(0, i - overlap)
            overlap_end = i
            overlap_chunk = ' '.join(sentences[overlap_start:overlap_end])
            chunk = overlap_chunk + ' ' + chunk
        
        chunks.append(chunk.strip())
        i += sentences_per_chunk
    
    logger.info(f"文本分割完成: {len(chunks)} 个chunks")
    return chunks

def vecDB(embeddings, chunks, name):
    """创建向量数据库"""
    try:
        import chromadb
        
        chroma_client = chromadb.Client()
        collection = chroma_client.create_collection(name=name)

        collection.add(
            embeddings=embeddings.tolist(),
            documents=chunks,
            metadatas=[{"source": "orangepi"} for _ in range(len(chunks))],
            ids=[f"id{str(i)}" for i in range(len(chunks))]
        )
        
        logger.info(f"向量数据库 '{name}' 创建完成: {len(chunks)} 个文档")
        return collection
        
    except Exception as e:
        logger.error(f"向量数据库创建失败: {e}")
        raise

def vecQuery(collection, question, topK=3):
    """向量查询"""
    logger.info(f"执行查询: '{question}'")
    
    query_embedding = embedding([question])
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=topK
    )
    
    logger.info(f"查询完成: 找到 {len(results['documents'][0])} 个相关文档")
    return results

def read_qa_from_csv(file_path):
    """读取CSV问答数据"""
    import csv
    questions = []
    answers = []

    try:
        with open(file_path, mode='r', encoding='utf-8') as file:
            reader = csv.reader(file)
            for row in reader:
                if len(row) >= 2:
                    questions.append(row[0].strip())
                    answers.append(row[1].strip())
        logger.info(f"读取QA数据: {len(questions)} 个问题")
    except Exception as e:
        logger.error(f"读取CSV失败: {e}")

    return questions, answers

def cs_composition_principle():
    """计算机组成原理知识库 - 使用您实际的文件"""
    # 使用您knowledge目录下的实际文件
    pdf_path = "knowledge/计算机组成原理-实验指导书-2025版.pdf"
    csv_path = "knowledge/计算机组成原理课程-问答数据.csv"
    
    logger.info("构建计算机组成原理知识库...")
    
    # 提取PDF文本
    extracted_text = extract_text_from_pdf(pdf_path)
    if not extracted_text:
        logger.error("PDF文本提取失败")
        return None
    
    # 分割文本
    chunks = split_text_by_sentences(extracted_text, 3, 1)
    
    # 读取QA数据
    questions, answers = read_qa_from_csv(csv_path)
    
    # 生成嵌入 - 使用您的本地模型
    logger.info("生成文本嵌入...")
    embeddings = embedding(chunks)
    
    # 合并QA嵌入
    if questions and answers:
        logger.info("生成QA嵌入...")
        q_embeddings = embedding(questions)
        a_embeddings = embedding(answers)
        
        import numpy as np
        embeddings = np.concatenate((embeddings, q_embeddings, a_embeddings))
        
        q_and_a = []
        for i in range(len(questions)):
            q_and_a.append(questions[i] + " " + answers[i])
        chunks.extend(q_and_a)
    
    # 创建向量数据库
    collection = vecDB(embeddings, chunks, "cs_composition_principle")
    return collection

def main():
    """主函数 - 专注于知识库构建和检索测试"""
    logger.info("🎯 启动RAG系统 - 使用项目内所有现有资源")
    
    try:
        # 导入必要的库
        import numpy as np
        import chromadb
        
        logger.info("✅ 核心依赖加载成功")
        
        # 构建知识库
        logger.info("开始构建知识库...")
        collection = cs_composition_principle()
        
        if not collection:
            logger.error("知识库构建失败")
            return
        
        # 测试检索功能
        test_questions = [
            "计算机组成原理的主要内容是什么？",
            "什么是CPU？", 
            "存储器有哪些类型？"
        ]
        
        logger.info("开始检索测试...")
        for question in test_questions:
            logger.info(f"测试问题: {question}")
            results = vecQuery(collection, question)
            
            print(f"\n问题: {question}")
            print("相关文档:")
            for i, doc in enumerate(results['documents'][0]):
                print(f"  {i+1}. {doc[:100]}...")
            print("-" * 50)
        
        logger.info("🎉 知识库构建和检索测试完成！")
        logger.info("💡 核心RAG功能已验证正常")
        
    except Exception as e:
        logger.error(f"系统启动失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
