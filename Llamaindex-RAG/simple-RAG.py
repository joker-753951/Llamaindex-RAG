#加载与读取文档 
import mimetypes 
import os,configparser 
import numpy as np
def loadtext(path): 
    path = path.rstrip() 
    path = path.replace('\n', '') 
    # 转换绝对路径 
    filename = os.path.abspath(path) 
    # 判断文档存在，并获得文档类型 
    filetype = '' 
    if os.path.isfile(filename): 
        filetype = mimetypes.guess_type(filename)[0] 
        print(filetype)
    else: 
        print(f"File {filename} not found") 
        return None 

    #读取文档内容 
    text = "" 
    if filetype != 'text/plain': 
        return None 
    else: 
        with open(filename, 'rb') as f: 
            text = f.read().decode('utf-8') 

        return text 

    #这里配置了一个简单的配置器，用于读取模型名称的配置，后面要用 
def getconfig(): 
    config = configparser.ConfigParser() 
    config.read('config.ini') 
    return dict(config.items("main")) 

import fitz  # PyMuPDF

def extract_text_from_pdf(pdf_path):
    # 打开 PDF 文件
    doc = fitz.open(pdf_path)
    text = ""
    
    # 遍历每一页并提取文本
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)  # 加载页面
        text += page.get_text()         # 提取文本
    text = text.replace("\n","")
    return text

import jieba,re 
 
def split_text_by_sentences(source_text: str,  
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

from sentence_transformers import SentenceTransformer

def embedding(chunks):
    model = SentenceTransformer('xiaobu-embedding-v2')
    embeddings = model.encode(chunks, normalize_embeddings=True)
    # similarity = embeddings_1 @ embeddings_2.T
    return embeddings

import chromadb

def vecDB(embeddings, chunks, name):
    chroma_client = chromadb.Client()
    collection = chroma_client.create_collection(name=name)

    # 将1024×21矩阵存在向量数据库内，并存上对应的文本
    collection.add(
        embeddings=embeddings,
        documents=chunks,
        metadatas=[{"source": "my_source"} for i in range(len(chunks))],
        ids=["id"+str(i) for i in range(len(chunks))]
    )
    return collection

def vecQuery(collection, question, topK=5):

    # 向量化提问问题"和体脂率最相关的是什么？其次相关的是什么？"
    query_embedding = embedding([question])

    # 与向量数据库内向量计算距离，找出最近的top5
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=topK
    )
    return results

import csv

def read_qa_from_csv(file_path):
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

def cs_composition_principle():
    pdf_path = "knowledge/计算机组成原理-实验指导书-2025版.pdf"  # 替换为你的 PDF 文件路径
    extracted_text = extract_text_from_pdf(pdf_path)
    # print(extracted_text)
    chunks = split_text_by_sentences(extracted_text, 5, 1)
    q, a = read_qa_from_csv("knowledge/计算机组成原理课程-问答数据.csv")
    embeddings = embedding(chunks)
    embeddings = np.concatenate((embeddings, embedding(q)))
    embeddings = np.concatenate((embeddings, embedding(a)))
    # print(len(embeddings))
    q_and_a = []
    for i in range(len(q)):
        q_and_a.append(q[i]+a[i])
    chunks.extend(q_and_a)
    chunks.extend(q_and_a)
    # print(len(chunks))
    collection = vecDB(embeddings, chunks, "cs_composition_principle")
    return collection
    
def cs_architecture():
    pdf_path = "knowledge/实验指导书.pdf"  # 替换为你的 PDF 文件路径
    extracted_text = extract_text_from_pdf(pdf_path)
    # print(extracted_text)
    chunks = split_text_by_sentences(extracted_text, 5, 1)
    embeddings = embedding(chunks)
    # print(len(embeddings))
    # print(len(chunks))
    collection = vecDB(embeddings, chunks, "cs_architecture")
    return collection

def subQuestions(question, tools_str):
    question_gen_prompt_templ = f""" 
    你是一个擅长问题拆解的助手。请根据用户提供的问题{question}和主题{tools_str}，将原问题分解为多个与这些主题相关的子问题。
    
    每条子问题必须满足以下条件：
    1. 与原问题相关；
    2. 只能归属给给定的主题列表中的**一个且唯一一个**主题；
    3. 如果某个子问题可能涉及多个主题，请对其进行重构，使其仅聚焦于一个主题，主题必须来自提供的列表内；
    4. 语言简洁明确；
    5. 不要重复或高度相似的问题；
    6. 如果问题不需要拆分，请直接按照格式将原问题输出；
    
    请按照以下 **思维链步骤（Chain of Thought）** 进行分析和输出：
    
    1. 首先，理解原问题的核心范畴和意图；
    2. 然后，逐一分析每个主题的内容范围；
    3. 接着，构思可以提出的具体问题；
    4. 对于每个问题，判断它是否适用于某个单一主题；
    5. 如果一个问题涉及多个主题，则重新构造该问题，使其只属于一个主题；
    6. 最后，将所有子问题整理成指定 JSON 格式输出。
    
    请以如下 **JSON 格式** 返回结果，不要包含任何额外解释或文字：
    ```json
    [
      {{
        "主题": "主题名称",
        "子问题": "子问题内容"
      }},
      ...
    ]
    ```
    重要说明：如果无法将某问题限定到单一主题，请跳过该问题而不是模糊归属。
    """
    subQs = chatbot(question_gen_prompt_templ)
    return subQs

import re
import json

def extract_json_array(text):
    # 使用正则表达式匹配整个JSON数组
    match = re.search(r"(?<=```json).*?(?=```)", text, re.DOTALL)
    
    if match:
        json_array_str = match.group(0)
        return json_array_str
    else:
        return None

from ollama import chat
from ollama import ChatResponse

model = "internlm/internlm3-8b-instruct"

def chat_with_knowledge(question, knowledge):
    print("________________________正在回答问题________________________________")
    response: ChatResponse = chat(model=model, messages=[
    {
        'role': 'user',
        'content': f'现在你有以下知识：{knowledge}，给你一个问题：{question}，请回答：',
        # 'content': f'给你一个问题：{question}，请回答：',
    },
    ])
    # 打印响应内容
    print(response['message']['content'])
    return response['message']['content']

def chatbot(question):
    response: ChatResponse = chat(model=model, messages=[
        {
            'role': 'user',
            'content': question,
        },
    ])
    # 打印响应内容
    print(response['message']['content'])
    return response['message']['content']

if __name__ == "__main__":    
    # 使用示例
    collection1 = cs_composition_principle()
    collection2 = cs_architecture()
    tools = {"计算机组成原理": collection1, "计算机体系结构": collection2}
    # question =input()
    question = "计算机组成原理与计算机体系结构有哪些相通之处？"
    # question = "不同级别的语言编写的程序有什么区别?哪种语言编写的程序能被硬件直接执行?"

    # print(question)
    
    subqs = subQuestions(question, list(tools.keys()))
    questions_list = extract_json_array(subqs).replace("\'", "\"")
    print(questions_list)
    if questions_list:
        questions_list = json.loads(questions_list)
    print(questions_list)
    subknowledges = []
    for item in questions_list:
        res = vecQuery(tools[item["主题"]], item["子问题"], 5)
        subknowledges.append(item["子问题"]+chat_with_knowledge(item["子问题"],res["documents"]).split("</think>")[-1])
    print(subknowledges)
    chat_with_knowledge(question,subknowledges)
    # question = "与程序中断方式相比，DMA方式有什么特点？"
    # question = "这本书出版社是什么？"
    # res = vecQuery(collection1, question, 5)
    # chat_with_knowledge(question,res["documents"])