import mimetypes 
import os,configparser 
import numpy as np
import fitz  # PyMuPDF
import jieba,re 
from sentence_transformers import SentenceTransformer
import chromadb
import csv

class VectorDB:
    def __init__(self, name):
        self.name = name
        self.len = 0
        self.chroma_client = chromadb.Client()
        self.collection = self.chroma_client.create_collection(name=name)
    
    # def loadtext(path): 
    #     path = path.rstrip() 
    #     path = path.replace('\n', '') 
    #     # 转换绝对路径 
    #     filename = os.path.abspath(path) 
    #     # 判断文档存在，并获得文档类型 
    #     filetype = '' 
    #     if os.path.isfile(filename): 
    #         filetype = mimetypes.guess_type(filename)[0] 
    #         print(filetype)
    #     else: 
    #         print(f"File {filename} not found") 
    #         return None 

    #     #读取文档内容 
    #     text = "" 
    #     if filetype != 'text/plain': 
    #         return None 
    #     else: 
    #         with open(filename, 'rb') as f: 
    #             text = f.read().decode('utf-8') 

    #         return text 

    def add_pdf(self, pdf_path, sentences_per_chunk=5, overlap=1):
        # 打开 PDF 文件
        doc = fitz.open(pdf_path)
        text = ""
        
        # 遍历每一页并提取文本
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)  # 加载页面
            text += page.get_text()         # 提取文本
        text = text.replace("\n","")
        chunks = self.split_text_by_sentences(text, sentences_per_chunk, overlap)
        embeddings = self.embedding(chunks)
        self.vecDB(embeddings, chunks)

    def add_qa(self, csv_path, q_column=0, a_column=1):
        q, a = self.read_qa_from_csv(csv_path)
        chunks = []
        chunks.extend(q)
        chunks.extend(a)
        embeddings = np.concatenate((self.embedding(q), self.embedding(a)))
        self.vecDB(embeddings, chunks)

    def read_qa_from_csv(self, file_path):
        """
        读取CSV文件的第一列和第二列，分别作为问题和答案。

        参数:
            file_path (str): CSV文件的路径。

        返回:
            tuple: 包含两个列表，第一个列表是问题，第二个列表是答案。
        """
        questions = []
        answers = []

        try:
            with open(file_path, mode='r', encoding='utf-8') as file:
                reader = csv.reader(file)
                for row in reader:
                    if len(row) >= 2:  # 确保至少有两列
                        questions.append(row[0].strip())  # 第一列作为问题
                        answers.append(row[1].strip())    # 第二列作为答案
        except FileNotFoundError:
            print(f"错误：文件未找到，请检查路径 '{file_path}' 是否正确。")
        except Exception as e:
            print(f"读取文件时发生错误：{e}")

        return questions, answers
    
    def split_text_by_sentences(self, source_text: str,  
                                sentences_per_chunk: int,  
                                overlap: int) -> list[str]: 
        """ 
        简单地把文档分割为多个知识块，每个知识块都包含指定数量的句子 
        """ 
        if sentences_per_chunk < 2: 
            raise ValueError("一个句子至少要有2个chunk！") 
        if overlap < 0 or overlap >= sentences_per_chunk - 1: 
            raise ValueError("overlap参数必须大于等于0，且小于sentences_per_chunk") 
        
        #简单化处理，用正则表达式分割句子 
        sentences = re.split('(?<=[。！？])\s*', source_text) 
        sentences = [sentence.strip() for sentence in sentences if sentence.strip() != ''] 
        
        if not sentences: 
            print("Nothing to chunk") 
            return [] 
    
        #处理overlap参数 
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
        return chunks 


    def embedding(self, chunks):
        model = SentenceTransformer('/data/LLMKG/Llamaindex-RAG/embedding_model/xiaobu-embedding-v2')
        embeddings = model.encode(chunks, normalize_embeddings=True)
        # similarity = embeddings_1 @ embeddings_2.T
        return embeddings


    def vecDB(self, embeddings, chunks):
        # 将1024×21矩阵存在向量数据库内，并存上对应的文本
        self.collection.add(
            embeddings=embeddings,
            documents=chunks,
            metadatas=[{"source": "my_source"} for i in range(len(chunks))],
            ids=["id"+str(i) for i in range(self.len, self.len+len(chunks), 1)]
        )
        self.len = self.len+len(chunks)

    def vecQuery(self, question, topK=5):

        # 向量化提问问题"和体脂率最相关的是什么？其次相关的是什么？"
        query_embedding = self.embedding([question])

        # 与向量数据库内向量计算距离，找出最近的top5
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=topK
        )
        return results["documents"]

if __name__ == "__main__":    
    # 使用示例
    DB1 = VectorDB("cs_composition_principle")
    DB1.add_pdf("/data/LLMKG/Llamaindex-RAG/knowledge/数字设计和计算机体系结构.pdf")
    DB1.add_qa("/data/LLMKG/Llamaindex-RAG/knowledge/计算机组成原理课程-问答数据.csv")
    res = DB1.vecQuery("完成一条指令分哪几个工作周期？")
    print(res)