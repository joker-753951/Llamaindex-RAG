from llama_index.core import PromptTemplate
from ollama import Client  # 假设 Ollama 提供了一个 Python 客户端

# 初始化 Ollama 客户端
ollama_client = Client()

# 定义提示模板
prompt_rewrite_temp = """\
您是一个聪明的查询生成器。请生成与以下查询相关的{num_queries}个查询问题 \n
注意每个查询问题都占一行 \n
我的查询：{query}
生成查询列表：
"""
prompt_rewrite = PromptTemplate(prompt_rewrite_temp)

# 查询转换的方法
def rewrite_query(query: str, num: int = 3):
    # 使用 Ollama 模型生成响应
    response = ollama_client.chat(
        model='deepseek:1.5b',  # 替换为您实际使用的 Ollama 模型名称
        messages=[{
            "role": "user",
            "content": prompt_rewrite.format(num_queries=num, query=query)
        }]
    )

    # 提取生成的文本
    generated_text = response['message']['content'].split("</think>")[-1]
    # generated_text = response['message']['content']

    # 假设大模型将每个查询问题都放在一行上
    queries = generated_text.strip().split("\n")
    return queries

# 测试函数
print(rewrite_query("不同级别的语言编写的程序有什么区别?哪种语言编写的程序能被硬件直接执行?"))