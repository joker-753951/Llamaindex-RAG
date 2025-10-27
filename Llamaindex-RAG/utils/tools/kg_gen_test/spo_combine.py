from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

# 初始化实体与关系抽取管道
relation_pipeline = pipeline(
    task=Tasks.entity_relation_extraction,
    model='damo/nlp_bert_entity-relation-extraction_chinese-base'
)

text = read_docx('example.docx')  # 替换为你的文件路径
result = relation_pipeline(text)

triplets = []

for item in result['output']:
    subject = item.get('head', '')
    relation = item.get('relation', '')
    object_ = item.get('tail', '')
    if subject and relation and object_:
        triplets.append((subject, relation, object_))

print("提取出的关系三元组：")
for t in triplets:
    print(t)

import networkx as nx
import matplotlib.pyplot as plt

G = nx.DiGraph()

for subj, rel, obj in triplets:
    G.add_node(subj)
    G.add_node(obj)
    G.add_edge(subj, obj, label=rel)

plt.figure(figsize=(10, 6))
pos = nx.spring_layout(G, k=0.5)
nx.draw(G, pos, with_labels=True, node_size=2000, node_color='skyblue', font_size=10, edge_color='gray')
edge_labels = nx.get_edge_attributes(G, 'label')
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)
plt.title("知识图谱")
plt.show()

import json

with open('knowledge_graph.json', 'w', encoding='utf-8') as f:
    json.dump(triplets, f, ensure_ascii=False, indent=2)

from pyvis.network import Network

net = Network(notebook=True, height="500px", width="100%", directed=True)

for subj, rel, obj in triplets:
    net.add_node(subj, label=subj)
    net.add_node(obj, label=obj)
    net.add_edge(subj, obj, title=rel)

net.show("knowledge_graph.html")