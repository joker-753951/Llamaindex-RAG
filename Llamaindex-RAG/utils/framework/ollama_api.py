from ollama import chat
from ollama import ChatResponse

model = "deepseek:7b"

def chat_with_knowledge(question):
    print("________________________正在回答问题________________________________")
    response: ChatResponse = chat(model=model, messages=[
    {
        'role': 'user',
        'content': f'给你一个问题：{question}，请回答：',
        # 'content': f'给你一个问题：{question}，请回答：',
    },
    ])
    # 打印响应内容
    print(response['message']['content'])
    return response['message']['content']

chat_with_knowledge("raspberry里有几个r？")