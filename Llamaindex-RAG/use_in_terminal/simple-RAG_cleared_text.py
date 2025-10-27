#!/usr/bin/env python3
"""
修复嵌入保存问题的 RAG 系统
确保嵌入结果只生成一次并永久保存
"""

import os
import sys
import logging
import time
import pickle
import numpy as np

# 性能优化设置
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 项目路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def save_embeddings_data(embeddings, chunks, filename="embeddings_data.pkl"):
    """保存嵌入数据和文本块"""
    try:
        data = {
            'embeddings': embeddings,
            'chunks': chunks,
            'saved_time': time.time()
        }
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
        logger.info(f"嵌入数据已保存到: {filename}")
        return True
    except Exception as e:
        logger.error(f"保存嵌入数据失败: {e}")
        return False

def load_embeddings_data(filename="embeddings_data.pkl"):
    """加载嵌入数据和文本块"""
    try:
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                data = pickle.load(f)
            logger.info(f"从文件加载嵌入数据: {filename}")
            return data['embeddings'], data['chunks']
        else:
            logger.info(f"嵌入数据文件不存在: {filename}")
            return None, None
    except Exception as e:
        logger.error(f"加载嵌入数据失败: {e}")
        return None, None

def load_cleared_text():
    """直接加载现有的 ClearedText.txt 文件"""
    cleared_text_path = os.path.join(project_root, "ClearedText.txt")
    
    if not os.path.exists(cleared_text_path):
        logger.error(f"ClearedText.txt 文件不存在: {cleared_text_path}")
        return None
    
    try:
        logger.info("加载 ClearedText.txt 文件...")
        with open(cleared_text_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        logger.info(f"成功加载 ClearedText.txt: {len(text)} 字符")
        return text
    except Exception as e:
        logger.error(f"加载 ClearedText.txt 失败: {e}")
        return None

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

def embedding(chunks):
    """嵌入生成 - 使用现有嵌入模型"""
    try:
        from sentence_transformers import SentenceTransformer
        import torch
        
        torch.set_num_threads(1)
        
        model_path = os.path.join(project_root, "xiaobu-embedding-v2")
        logger.info(f"加载本地嵌入模型: {model_path}")
        
        start_time = time.time()
        model = SentenceTransformer(model_path)
        model.to('cpu')
        
        load_time = time.time() - start_time
        logger.info(f"模型加载耗时: {load_time:.2f}秒")
        
        # 小批次处理
        batch_size = 2
        all_embeddings = []
        
        logger.info(f"开始嵌入生成，总文本数: {len(chunks)}")
        
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            batch_embeddings = model.encode(batch, normalize_embeddings=True)
            all_embeddings.extend(batch_embeddings)
            
            progress = min(i + batch_size, len(chunks))
            if i % 10 == 0:  # 每10个文本记录一次进度
                logger.info(f"嵌入进度: {progress}/{len(chunks)}")
        
        embeddings_array = np.array(all_embeddings)
        total_time = time.time() - start_time
        logger.info(f"嵌入生成完成: {len(chunks)}个文本 -> {embeddings_array.shape}, 耗时: {total_time:.2f}秒")
        
        return embeddings_array
        
    except Exception as e:
        logger.error(f"嵌入失败: {e}")
        raise

def create_vector_database(embeddings, chunks, name):
    """创建向量数据库 - 每次启动时重新创建，但使用保存的嵌入"""
    try:
        import chromadb
        
        chroma_client = chromadb.Client()
        collection = chroma_client.create_collection(name=name)

        # 验证数据长度一致性
        logger.info(f"验证数据长度 - 嵌入: {len(embeddings)}, 文档: {len(chunks)}")
        
        if len(embeddings) != len(chunks):
            logger.error(f"数据长度不匹配: 嵌入({len(embeddings)}) != 文档({len(chunks)})")
            # 截取到最小长度
            min_length = min(len(embeddings), len(chunks))
            embeddings = embeddings[:min_length]
            chunks = chunks[:min_length]
            logger.info(f"已截取到相同长度: {min_length}")

        # 分批添加以避免内存问题
        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            end_idx = min(i + batch_size, len(chunks))
            batch_embeddings = embeddings[i:end_idx].tolist()
            batch_chunks = chunks[i:end_idx]
            batch_ids = [f"id{str(j)}" for j in range(i, end_idx)]
            
            collection.add(
                embeddings=batch_embeddings,
                documents=batch_chunks,
                metadatas=[{"source": "cleared_text"} for _ in range(len(batch_chunks))],
                ids=batch_ids
            )
            
            if i > 0 and i % 500 == 0:
                logger.info(f"向量数据库构建进度: {end_idx}/{len(chunks)}")
        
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

def build_or_load_knowledge_base():
    """构建或加载知识库 - 核心修复函数"""
    csv_path = "knowledge/计算机组成原理课程-问答数据.csv"
    
    # 首先尝试加载已保存的嵌入数据
    saved_embeddings, saved_chunks = load_embeddings_data()
    
    if saved_embeddings is not None and saved_chunks is not None:
        logger.info("✅ 使用已保存的嵌入数据，快速构建向量数据库...")
        # 直接使用保存的嵌入数据创建向量数据库
        collection = create_vector_database(saved_embeddings, saved_chunks, "cs_composition_principle")
        return collection
    
    # 如果没有保存的数据，则重新构建
    logger.info("未找到保存的嵌入数据，开始构建新知识库...")
    logger.info("从 ClearedText.txt 构建知识库...")
    
    # 加载现有文本
    cleared_text = load_cleared_text()
    if not cleared_text:
        logger.error("无法加载 ClearedText.txt")
        return None
    
    # 分割文本
    chunks = split_text_by_sentences(cleared_text, 3, 1)
    
    # 读取QA数据
    questions, answers = read_qa_from_csv(csv_path)
    
    # 生成文本嵌入
    logger.info("生成文本嵌入...")
    text_embeddings = embedding(chunks)
    
    # 处理QA数据
    if questions and answers:
        logger.info("生成QA对嵌入...")
        # 将问题和答案合并为QA对
        qa_pairs = []
        for i in range(len(questions)):
            qa_pairs.append(f"问题: {questions[i]} 答案: {answers[i]}")
        
        qa_embeddings = embedding(qa_pairs)
        
        # 合并嵌入和文档
        embeddings = np.concatenate((text_embeddings, qa_embeddings))
        chunks.extend(qa_pairs)
    else:
        embeddings = text_embeddings
    
    logger.info(f"最终数据 - 嵌入: {len(embeddings)}, 文档: {len(chunks)}")
    
    # 保存嵌入数据供下次使用
    save_embeddings_data(embeddings, chunks)
    
    # 创建向量数据库
    collection = create_vector_database(embeddings, chunks, "cs_composition_principle")
    return collection

def interactive_query(collection):
    """交互式查询"""
    logger.info("进入交互式查询模式...")
    logger.info("输入 'quit' 或 '退出' 结束程序")
    
    while True:
        try:
            question = input("\n请输入您的问题: ").strip()
            
            if question.lower() in ['quit', '退出', 'exit']:
                logger.info("退出交互式查询")
                break
                
            if not question:
                print("问题不能为空，请重新输入")
                continue
                
            # 执行查询
            start_time = time.time()
            results = vecQuery(collection, question)
            query_time = time.time() - start_time
            
            print(f"\n问题: {question}")
            print(f"查询耗时: {query_time:.2f}秒")
            print("相关文档:")
            
            for i, doc in enumerate(results['documents'][0]):
                print(f"\n{i+1}. {doc}")
            
            print("-" * 80)
            
        except KeyboardInterrupt:
            logger.info("用户中断程序")
            break
        except Exception as e:
            logger.error(f"查询过程中出错: {e}")
            print(f"查询出错: {e}")

def main():
    """主函数"""
    logger.info("🎯 启动修复版 RAG 系统 - 嵌入数据将永久保存")
    
    try:
        import chromadb
        
        logger.info("✅ 核心依赖加载成功")
        
        # 构建或加载知识库
        collection = build_or_load_knowledge_base()
        
        if not collection:
            logger.error("知识库构建失败")
            return
        
        # 简单检索测试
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
        
        logger.info("🎉 RAG系统运行成功！")
        
        # 进入交互式查询模式
        interactive_query(collection)
        
    except Exception as e:
        logger.error(f"系统启动失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
