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
