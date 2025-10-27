from ollama import chat
from ollama import ChatResponse

def chatbot(question):
    response: ChatResponse = chat(model='deepseek:7b', messages=[
        {
            'role': 'user',
            'content': question,
        },
    ])
    # 打印响应内容
    print(response['message']['content'])
    return response['message']['content']

def subQ(question, tools_str):
    question_gen_prompt_templ = f""" 
    你是一个擅长问题拆解的助手。请根据用户提供的问题{question}和主题{tools_str}，将原问题分解为多个与这些主题相关的子问题。
    
    每条子问题必须满足以下条件：
    1. 与原问题相关；
    2. 只能归属给给定的主题列表中的**一个且唯一一个**主题；
    3. 如果某个子问题可能涉及多个主题，请对其进行重构，使其仅聚焦于一个主题，主题必须来自提供的列表内；
    4. 语言简洁明确；
    5. 不要重复或高度相似的问题；
    
    请按照以下 **思维链步骤（Chain of Thought）** 进行分析和输出：
    
    1. 首先，理解原问题的核心范畴和意图；
    2. 然后，逐一分析每个主题的内容范围；
    3. 接着，构思可以提出的具体问题；
    4. 对于每个问题，判断它是否适用于某个单一主题；
    5. 如果一个问题涉及多个主题，则重新构造该问题，使其只属于一个主题；
    6. 最后，将所有子问题整理成指定 JSON 格式输出。
    
    请以如下 **JSON 格式** 返回结果，不要包含任何额外解释或文字：
    
    [
      {{
        "主题": "主题名称",
        "子问题": "子问题内容"
      }},
      ...
    ]

    重要说明：如果无法将某问题限定到单一主题，请跳过该问题而不是模糊归属。
    """
    subQs = chatbot(question_gen_prompt_templ)

def knowledge1(question):

    return None

def knowledge2(question):

    return None


if __name__ == "__main__":
    Q = "计算机组成原理与计算机体系结构有哪些相通之处？"
    tools = {"计算机组成原理": knowledge1, "计算机体系结构": knowledge2}
    subQ(Q, list(tools.keys()))