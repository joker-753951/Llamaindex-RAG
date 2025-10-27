#!/bin/bash
echo "=== 基于 ClearedText.txt 的 RAG 系统启动 ==="

cd /wgzzz/Llamaindex-RAG

# 检查必要文件
echo "检查必要文件..."
if [ ! -f "ClearedText.txt" ]; then
    echo "❌ 错误: ClearedText.txt 文件不存在"
    echo "请确保 ClearedText.txt 文件在项目根目录中"
    exit 1
fi

if [ ! -d "xiaobu-embedding-v2" ]; then
    echo "❌ 错误: 嵌入模型目录不存在"
    exit 1
fi

# 激活conda环境
echo "激活conda环境..."
source ~/miniconda3/bin/activate rag

# 设置性能优化环境变量
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

# 启动系统
echo "启动RAG系统..."
python simple-RAG_cleared_text.py
