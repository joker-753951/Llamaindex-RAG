from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# 模拟的Python提供的字典数据
topics_dict = {
    "计算机": ["计算机体系结构", "计算机组成原理"],
    "机械": ["机器人"]
}

# 初始化历史记录列表
history_list = ["历史记录1", "历史记录2", "历史记录3", "历史记录4"]

@app.route('/')
def index():
    return render_template('index.html', history_list=history_list)

@app.route('/get_response', methods=['POST'])
def get_response():
    user_message = request.json['message']
    selected_topics = request.json.get('selected_topics', {})
    
    print("User Message:", user_message)  # 打印用户消息
    print("Selected Topics:", selected_topics)  # 打印被勾选的二级复选框
    
    response = "你是谁"
    thinking = "你在说什么？"
    answer = "这是我的回答"
    recommendations = ["推荐内容1", "推荐内容2", "推荐内容3"]
    return jsonify({
        'response': response,
        'thinking': thinking,
        'answer': answer,
        'recommendations': recommendations
    })

@app.route('/get_topics')
def get_topics():
    return jsonify(topics_dict)

@app.route('/get_history')
def get_history():
    return jsonify(history_list)

if __name__ == '__main__':
    app.run(debug=True)