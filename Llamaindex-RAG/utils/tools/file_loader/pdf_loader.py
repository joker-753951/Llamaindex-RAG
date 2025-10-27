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