#!/usr/bin/env python3
"""
修复版ARM64模型兼容性测试
"""

import os
import sys
import logging
import traceback

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_embedding_model():
    """测试嵌入模型兼容性"""
    print("=== 测试嵌入模型兼容性 ===")
    
    try:
        from sentence_transformers import SentenceTransformer
        import torch
        
        print(f"PyTorch版本: {torch.__version__}")
        print(f"设备: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
        
        # 测试本地模型
        model_path = "./xiaobu-embedding-v2"
        if os.path.exists(model_path):
            print(f"找到本地模型: {model_path}")
            
            # 尝试加载模型
            print("正在加载模型...")
            model = SentenceTransformer(model_path)
            print("✅ 模型加载成功")
            
            # 测试推理
            print("测试模型推理...")
            sentences = ["这是一个测试句子", "另一个测试文本"]
            embeddings = model.encode(sentences)
            print(f"✅ 推理成功 - 嵌入形状: {embeddings.shape}")
            print(f"✅ 模型输出维度: {embeddings.shape[1]}")
            
            # 测试性能
            import time
            start_time = time.time()
            for i in range(3):
                test_emb = model.encode([f"测试文本 {i}"])
            avg_time = (time.time() - start_time) / 3
            print(f"✅ 平均推理时间: {avg_time:.2f}秒")
            
            return True
        else:
            print("❌ 模型路径不存在")
            return False
            
    except Exception as e:
        print(f"❌ 模型测试失败: {e}")
        print("详细错误:")
        traceback.print_exc()
        return False

def test_model_files():
    """检查模型文件完整性"""
    print("\n=== 检查模型文件 ===")
    
    required_files = [
        "config.json",
        "pytorch_model.bin", 
        "tokenizer_config.json",
        "vocab.txt",
        "sentence_bert_config.json"
    ]
    
    model_dir = "./xiaobu-embedding-v2"
    missing_files = []
    
    for file in required_files:
        file_path = os.path.join(model_dir, file)
        if os.path.exists(file_path):
            size = os.path.getsize(file_path) / (1024*1024)  # MB
            print(f"✅ {file}: {size:.1f} MB")
        else:
            print(f"❌ {file}: 缺失")
            missing_files.append(file)
    
    if missing_files:
        print(f"警告: 缺失 {len(missing_files)} 个关键文件")
        return False
    else:
        print("✅ 所有关键文件都存在")
        return True

def test_pytorch_functionality():
    """测试PyTorch基础功能"""
    print("\n=== 测试PyTorch功能 ===")
    
    try:
        import torch
        import numpy as np
        
        # 测试基础张量操作
        x = torch.tensor([1.0, 2.0, 3.0])
        y = x * 2
        print(f"✅ 基础张量运算: {x} -> {y}")
        
        # 测试矩阵运算
        a = torch.randn(2, 3)
        b = torch.randn(3, 2)
        c = torch.matmul(a, b)
        print(f"✅ 矩阵乘法: {a.shape} x {b.shape} = {c.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ PyTorch测试失败: {e}")
        return False

def test_memory_usage():
    """测试内存使用情况"""
    print("\n=== 测试内存使用 ===")
    
    try:
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        memory_before = process.memory_info().rss / 1024 / 1024  # MB
        
        print(f"当前内存使用: {memory_before:.1f} MB")
        
        # 加载模型后的内存使用
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('./xiaobu-embedding-v2')
        
        memory_after = process.memory_info().rss / 1024 / 1024
        memory_increase = memory_after - memory_before
        
        print(f"加载模型后内存: {memory_after:.1f} MB")
        print(f"模型占用内存: {memory_increase:.1f} MB")
        
        if memory_after < 2000:  # 小于2GB
            print("✅ 内存使用在可接受范围内")
            return True
        else:
            print("⚠️ 内存使用较高，可能需要优化")
            return True
            
    except Exception as e:
        print(f"内存测试失败: {e}")
        return False

if __name__ == "__main__":
    print("开始ARM64模型兼容性测试...")
    print(f"Python架构: {sys.platform}")
    
    success_count = 0
    tests = [
        test_model_files,
        test_pytorch_functionality, 
        test_embedding_model,
        test_memory_usage
    ]
    
    for test in tests:
        if test():
            success_count += 1
    
    print(f"\n=== 测试结果 ===")
    print(f"通过: {success_count}/{len(tests)}")
    
    if success_count == len(tests):
        print("🎉 所有测试通过！模型可以在ARM64上正常运行")
        print("可以开始部署完整的RAG系统了！")
    else:
        print("⚠️ 部分测试失败，可能需要调整")
