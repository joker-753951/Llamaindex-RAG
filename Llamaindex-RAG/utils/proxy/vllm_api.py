import os
import numpy as np
import torch
import torchvision
import transformers
import vllm

# 配置你的模型路径
MODEL_PATH = '/root/lj1/deepseek-7B/DeepSeek-R1-Distill-Qwen-7B'

llm = vllm.LLM(
    model=MODEL_PATH,
    gpu_memory_utilization=0.95,
    max_model_len=2048,
    tensor_parallel_size=4,
    enable_prefix_caching=True,
    max_num_batched_tokens=51200
)

# 定义采样参数
sampling_params = vllm.SamplingParams(temperature=0.6,
                                      top_p=0.95,
                                      max_tokens=8192,
                                      stop_token_ids=[151329, 151336, 151338])

while True:
    ques = input("请输入你的问题：")
    output = llm.generate([ques], sampling_params)
    print(f"Prompt:\n{ques}")
    print(f"Generated text:\n<think>\n{output[0].outputs[0].text}")
    print("\n")