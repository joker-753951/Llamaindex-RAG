#加载与读取文档 
import mimetypes 
import os,configparser 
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

from ollama import chat
from ollama import ChatResponse

def chatbot(knowledge):
    response: ChatResponse = chat(model='Qwen2.5-7b', messages=[
    {
        'role': 'user',
        'content': '现在你有以下文本：'+str(knowledge)+'，清理里面影响语义理解的无用符号，乱码等字符，清洗后的文本确保是一个完整且有意义的句子，按照格式输出一行:{\"清理结果\":\"\"}',
        # 'content': f'给你一个问题：{question}，请回答：',
    },
    ])
    # 打印响应内容
    return response['message']['content']

if __name__ == "__main__":
    # text = loadtext("/data/LLMKG/Llamaindex-RAG/knowledge/指令.txt")
    # print(text)    
    
    # 使用示例
    pdf_path = "/data/LLMKG/Llamaindex-RAG/knowledge/组成原理（第3版）-电子版.pdf"  # 替换为你的 PDF 文件路径
    extracted_text = extract_text_from_pdf(pdf_path)
    # print(extracted_text)
    chunks = split_text_by_sentences(extracted_text, 5, 1)
    cleared_file = open("ClearedText.txt", "w")
    cleared_file.close()
    cleared_file = open("ClearedText.txt", "a")
    for chunk in chunks:
        response = chatbot(chunk)
        response = response.replace("\n","")
        cleared_file.write(f"{response}\n")
        cleared_file.flush()
