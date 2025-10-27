import re

def extract_json_array(text):
    # 使用正则表达式匹配整个JSON数组
    match = re.search(r"(?<=```json).*?(?=```)", text, re.DOTALL)
    
    if match:
        json_array_str = match.group(0)
        return json_array_str
    else:
        return None

# 示例用法
sample_text = '''
```json
[
    {
        "主题": "计算机体系结构",
        "子问题": "解释不同层次的程序（机器码、汇编语言、高级语言）之间的区别，并说明它们在计算机系统中的位置。"
    },
    {
        "主题": "计算机体系结构",
        "子问题": "描述为什么汇编语言比高级编程语言更容易直接与硬件交互。"
    },
    {
        "主题": "计算机体系结构",
        "子问题": "解释机器码和指令集的概念，并说明它们在程序执行中的作用。"
    },
    {
        "主题": "计算机组成原理",
        "子问题": "说明哪种编程语言的程序可以直接被硬件解析执行，而无需中间层的解释或编译器处理。"
    },
    {
        "主题": "计算机体系结构",
    }
]
```
'''

json_array = extract_json_array(sample_text)

if json_array:
    print("提取出的JSON数组：")
    print(json_array)
else:
    print("未找到有效的JSON数组。")