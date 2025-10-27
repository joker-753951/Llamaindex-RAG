from docx import Document

def read_docx(file_path):
    doc = Document(file_path)
    
    # 提取所有段落的文字并合并成一个字符串
    full_text = '\n'.join([paragraph.text for paragraph in doc.paragraphs])
    
    return full_text

file_path = '../knowledge/计算机系统结构实验.docx'  
text_content = read_docx(file_path)

print(text_content)