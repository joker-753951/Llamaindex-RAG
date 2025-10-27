# RAG 问答系统 - 多架构支持项目

这是一个基于检索增强生成（RAG）的智能问答系统，支持在 x86_64 和 ARM64 架构上运行。项目已成功迁移到香橙派开发板，展示了跨平台部署的能力。

## 🌟 项目简介

本项目是一个完整的 RAG 问答系统，能够处理 PDF 文档并基于文档内容进行智能问答。系统采用模块化设计，支持 Web 界面交互和命令行交互两种方式。

### 核心功能

- 📚 PDF 文档解析与文本提取
- 🔍 向量检索与语义搜索  
- 💬 基于上下文的智能问答
- 🌐 Web 界面交互
- 📱 多架构支持（x86_64 / ARM64）
- 🎯 中文优化嵌入模型

## 🏗️ 项目结构

```
Llamaindex-RAG/
├── main_ui.py                          # Flask Web 后端主程序
├── simple-RAG.py                       # 原始 RAG 系统
├── use_in_terminal/                    # 终端使用版本
│   ├── simple-RAG_cleared_text.py      # 基于ClearedText的RAG
│   └── start_cleared_text.sh           # 启动脚本
├── ClearedText.txt                     # 预处理文本数据
├── env_arm64.yml                       # ARM64 环境配置
├── env_x86.yml                         # x86_64 环境配置
├── embeddings_data.pkl                 # 嵌入数据缓存
├── knowledge/                          # 知识库文件
│   ├── 计算机组成原理-实验指导书-2025版.pdf
│   ├── 实验指导书.pdf
│   ├── 计算机组成原理课程-问答数据.csv
│   └── 计算机硬件课程群-问答数据.xlsx
├── xiaobu-embedding-v2/                # 中文嵌入模型
│   ├── config.json
│   ├── pytorch_model.bin
│   ├── tokenizer_config.json
│   └── vocab.txt
├── src/                                # 源代码模块
│   ├── embedding/                      # 嵌入模型
│   └── ReRank/                         # 重排序模块
├── utils/                              # 工具函数
│   ├── framework/                      # 核心框架
│   ├── vecDB/                          # 向量数据库
│   ├── proxy/                          # API代理
│   └── tools/                          # 工具集
├── templates/                          # Web模板
│   └── index.html
├── ui/                                 # UI相关文件（x86_64使用）
└── static/                             # 静态资源
```

## 🖥️ x86_64 架构部署

### 环境要求

- x86_64 架构 CPU
- NVIDIA GPU (可选，用于加速)
- 至少 8GB RAM
- 20GB 可用存储空间

### 环境配置

1. **创建 Conda 环境**

   ```bash
   conda env create -f env_x86.yml
   conda activate rag
   ```

2. **验证环境**

   ```bash
   python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
   ```

### 运行方式

#### 方式一：Web 界面 (推荐)

```bash
python main_ui.py
```

访问 `http://localhost:5000`

#### 方式二：终端命令行

```bash
cd use_in_terminal
python simple-RAG_cleared_text.py
# 或使用启动脚本
./start_cleared_text.sh
```

#### 方式三：原始 RAG 系统

```bash
python simple-RAG.py
```

### x86_64 特性

- ✅ GPU 加速支持 (CUDA)
- ✅ 更快的模型推理
- ✅ 完整的研究工具链
- ✅ 开发调试友好

## 📱 ARM64 架构部署 (香橙派)

### 环境要求

- ARM64 架构开发板 (香橙派 AIpro)
- 至少 4GB RAM  
- 16GB 可用存储空间
- 无 GPU 要求 (纯 CPU 运行)

### 环境配置

1. **使用 Mamba 加速安装** (推荐)

   ```bash
   conda install mamba -c conda-forge
   mamba env create -f env_arm64.yml
   conda activate rag
   ```

2. **或者使用 Conda** (较慢)

   ```bash
   conda env create -f env_arm64.yml
   conda activate rag
   ```

3. **验证环境**

   ```bash
   python -c "import torch; print(f'ARM64 PyTorch: {torch.__version__}')"
   ```

### 运行方式

#### Web 界面 (推荐)

```bash
python main_ui.py
```

访问 `http://<香橙派IP>:5000`

#### 终端命令行

```bash
cd use_in_terminal
python simple-RAG_cleared_text.py
```

### ARM64 优化特性

- ✅ 纯 CPU 优化配置
- ✅ 内存使用优化 (批处理大小=2)
- ✅ 线程数限制避免过载
- ✅ ARM64 兼容的包版本
- ✅ PDF 处理兼容性 (pdfplumber)

## ⚙️ 核心模块说明

### 嵌入模型

- **xiaobu-embedding-v2**: 专门优化的中文嵌入模型
- 支持本地部署，无需网络连接
- 在 ARM64 上经过充分测试

### 向量检索

- **ChromaDB**: 轻量级向量数据库
- 支持持久化存储
- 跨架构兼容

### 文档处理

- **PDF 解析**: 支持多种 PDF 处理库
- **文本分割**: 智能句子分割与重叠处理
- **缓存机制**: 嵌入数据持久化保存

## 🚀 快速开始

### 首次运行

1. 系统会自动处理 PDF 文档并生成嵌入
2. 嵌入数据会保存为 `embeddings_data.pkl` 供后续使用
3. 首次运行可能需要 5-10 分钟处理数据

### 后续运行

- 直接使用缓存的嵌入数据
- 启动时间大幅缩短
- 支持即时问答

### 启动脚本

```bash
# 终端版本快速启动
cd use_in_terminal
chmod +x start_cleared_text.sh
./start_cleared_text.sh

# Web版本启动
python main_ui.py
```


## 🔧 故障排除

### 常见问题

1. **环境安装失败 (ARM64)**

   ```bash
   # 使用 Mamba 替代 Conda 加速安装
   conda install mamba -c conda-forge
   mamba env create -f env_arm64.yml
   ```

2. **内存不足**

   ```bash
   # 在代码中减少批处理大小
   # 修改 simple-RAG_cleared_text.py 中的 batch_size = 1
   ```

3. **PDF 处理错误**

   ```bash
   # ARM64 使用 pdfplumber 替代 pymupdf
   pip install pdfplumber
   ```

4. **模型文件缺失**

   ```
   请确保 xiaobu-embedding-v2 目录包含完整的模型文件：
   - pytorch_model.bin (1.2GB)
   - config.json
   - tokenizer_config.json  
   - vocab.txt
   ```

### 日志查看

系统会自动生成运行日志，包含详细的处理信息。检查 `nohup.out` 文件查看运行日志。

## 🛠️ 开发指南

### 代码架构

- **main_ui.py**: Flask Web 后端，集成完整的 RAG 功能
- **use_in_terminal/**: 终端专用版本，优化命令行体验
- **src/**: 核心算法模块（嵌入、重排序）
- **utils/**: 工具类和框架代码

### 扩展开发

- 添加新的文档处理器到 `utils/tools/file_loader/`
- 集成其他嵌入模型到 `src/embedding/`
- 扩展 Web 界面功能到 `templates/index.html`

### 测试验证

```bash
# 运行兼容性测试
python test_compatibility.py

# 验证核心功能
python ready.py
```

## 📝 迁移经验

### ARM64 迁移关键点

1. **包兼容性**: 使用 conda-forge 的 ARM64 包
2. **PDF 处理**: 从 pymupdf 切换到 pdfplumber 避免段错误
3. **性能优化**: 设置线程数限制和批处理大小
4. **内存管理**: 强制垃圾回收和分块处理

### 已验证的 ARM64 兼容组件

- ✅ PyTorch 2.9.0
- ✅ ChromaDB
- ✅ Sentence-Transformers  
- ✅ Flask
- ✅ pdfplumber
- ✅ 所有核心 Python 科学计算栈

## 🤝 贡献指南

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

本项目采用 MIT 许可证。

## 🙏 致谢

- 感谢香橙派社区提供的 ARM64 支持
- 感谢 Conda-Forge 提供的 ARM64 包
- 感谢开源社区的各种工具和库

---

**注意**: 模型文件 'xiaobu-embedding-v2/pytorch_model.bin' (1.2GB)'embeddings_data.pkl''nohup.out''__pycache__/''result.txt' 由于大小限制及其他原因未包含在仓库中，请从原始来源获取并放置在对应目录。另外，可以自行进行PDF提取以及文本分割。
