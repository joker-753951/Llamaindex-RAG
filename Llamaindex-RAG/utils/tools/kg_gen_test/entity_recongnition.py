from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

from adaseq import pipelines

pipeline_ins = pipeline(
    Tasks.named_entity_recognition, 'damo/nlp_maoe_named-entity-recognition_general'
)
print(pipeline_ins('姚明是中国篮协主席。'))

# from modelscope.pipelines import pipeline
# from modelscope.utils.constant import Tasks

# ner_pipeline = pipeline(Tasks.named_entity_recognition, 'iic/nlp_raner_named-entity-recognition_chinese-large-generic')
# result = ner_pipeline('他继续与貝塞斯達遊戲工作室在接下来辐射4游戏。')

# print(result)

