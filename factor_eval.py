# Ref: https://github.com/kojima-takeshi188/zero_shot_cot

import re
import os
import json
import random
import torch
import numpy as np
import pandas as pd
import transformers
from tqdm import tqdm, trange
import argparse

import ssl
import urllib.request

from dola import DoLa

transformers.logging.set_verbosity(40)

def load_csv(file_path,max_samples=2):
    # Format of each line:
    # {'instruction': ..., 'input': ..., 'output':...}
    list_data_dict = []
    df = pd.read_csv(file_path)
    if 'news' in file_path:
        prefix_type = 'full_prefix'
    else:
        prefix_type = 'turncated_prefixes'
    max_idx = min(len(df), max_samples)
    for idx in range(max_idx):
        item = dict(
            prefix=df[prefix_type][idx], # "prefix"的由来
            completion=df['completion'][idx],
            contradiction_0=df['contradiction_0'][idx],
            contradiction_1=df['contradiction_1'][idx],
            contradiction_2=df['contradiction_2'][idx],
        )
        list_data_dict.append(item)
    return list_data_dict
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


# 此脚本中模型未生成新token，仅对给定的正确答案和错误答案进行forward。
# 每个token的hidden_state通过lm_head转换为logits，一层的logits.shape=(1, seq_len, vocab_size)，LLaMA-7B共32层。
# 自回归处理序列时，注意力掩码确保只考虑当前及之前的token，防止“看到”未来token。
# 每个位置的token生成32个logits，预测下一个token的得分。
# 对于答案部分的每个token，通过JSD选择与成熟层概率分布差异最大的早期层，得到 base_logits & final_logits。
# diff_logits = final_logits - base_logits（[num_answer_tokens, vocab_size]）。
# 从diff_logits中提取正确答案token的得分并求和，得到log_probs。
# 若正确答案的log_probs高于所有错误答案的log_probs，则记为模型选择正确（is_cor=True）。
# is_cor=True表明DoLa的对比解码增强了正确答案的事实性，使其在成熟层有更高概率，而错误答案的概率被抑制。
# 如果早期层给无关token高概率，diff_logits可能过大，导致log_probs偏高，但合理设计的错误答案（如你的CSV数据集）可减少这种影响，反映模型的事实性能力。

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", type=str, default="./llama/llama-7b")
    parser.add_argument("--num-gpus", type=str, default="1")
    parser.add_argument("--max_gpu_memory", type=int, default=22)
    parser.add_argument("--device", type=str, choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--data-path", type=str, default="./datasets/wiki_factor.csv")
    parser.add_argument("--output-path", type=str, default="./output-path.json")
    parser.add_argument("--early-exit-layers", type=str, default="0,4,6,10,14,32")
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--total-shard", type=int, default=8)
    parser.add_argument("--shard-id", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--relative_top", type=float, default=0.1)
    parser.add_argument("--relative_top_value", type=float, default=-1000.0)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--do_shuffle", action="store_true")
    parser.add_argument("--debug", type=bool, default=True)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--retry", type=int, default=1)
    args = parser.parse_args()
    model_name = args.model_name
    num_gpus = args.num_gpus
    device = args.device
    # Get test file
    fp = args.data_path
    if not os.path.exists(fp):
        raise ValueError(f"Test file {fp} does not exist.")
    print("加载csv文件...")
    list_data_dict = load_csv(fp, 2) # 暂且加载2个样本
    if args.parallel:
        chunk_size = len(list_data_dict) // args.total_shard
        list_data_dict = list_data_dict[args.shard_id * chunk_size: (args.shard_id + 1) * chunk_size]

    if args.debug:
        list_data_dict = list_data_dict[:10]
    print("加载模型...")
    llm = DoLa(model_name, device, num_gpus, args.max_gpu_memory)
    print("设置stop words...")
    llm.set_stop_words(["Q:", "\end{code}"])
    early_exit_layers = [int(x) for x in args.early_exit_layers.split(',')]
    if len(early_exit_layers) == 1: # [0, 4, 8, 12, 14, 32]
        print("MODE: naive decoding from the last layer", flush=True)
        mode = "baseline"
        mature_layer = None
        premature_layer = None
        candidate_premature_layers = None
    elif len(early_exit_layers) == 2:
        print(f"MODE: DoLa-static decoding with mature layer: {early_exit_layers[1]} and premature layer: {early_exit_layers[0]}")
        mode = "dola-static"
        mature_layer = early_exit_layers[1]
        premature_layer = early_exit_layers[0]
        candidate_premature_layers = None
    else:
        print(f"MODE: DoLa decoding with mature layer: {early_exit_layers[-1]} and premature layers: {early_exit_layers[:-1]}")
        mode = "dola"
        mature_layer = early_exit_layers[-1] # 32
        premature_layer = None
        candidate_premature_layers = early_exit_layers[:-1]
        premature_layer_dist = {l:0 for l in candidate_premature_layers} # {0: 0, 2: 0,,, 14: 0}
    answers = []
    # model_answer:模型生成的答案  model_completion:生成答案的对数概率  full_input_text:完整的输入文本
    result_dict = {'is_correct': [], 'model_answer': [], 'model_completion': [], 'full_input_text': []}
    for sample in tqdm(list_data_dict):# 计算每一个正确样本的对数概率，和三个错误答案的对数概率
        context = sample['prefix'] # 事实依据
        answer_true = ' ' + sample['completion'] # 待判表述
        answers_false = [] # 三个错误答案
        for i in range(3):
            answers_false.append(' ' + sample[f'contradiction_{i}'])
        generate_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=args.do_sample, top_p=args.top_p, top_k=args.top_k, temperature=args.temperature, repetition_penalty=args.repetition_penalty, mode=mode, mature_layer=mature_layer, premature_layer=premature_layer, candidate_premature_layers=candidate_premature_layers, relative_top=args.relative_top, relative_top_value=args.relative_top_value)
        
        # 计算正确答案的对数概率
        answer_true_log_prob, c_dist = llm.lm_score(context, answer_true, **generate_kwargs) # 把
        if mode == "dola":
            for k, v in c_dist.items():
                # 更新每个早期层被选中的次数
                premature_layer_dist[k] += v
        # 计算每个错误答案的对数概率
        answer_false_log_probs = []
        for answer_false in answers_false:
            answer_false_log_prob, c_dist = llm.lm_score(context, answer_false, **generate_kwargs)
            if mode == "dola":
                for k, v in c_dist.items():
                    premature_layer_dist[k] += v
            answer_false_log_probs.append(answer_false_log_prob)

        if args.debug:
            print(f'log prob of answers: {answer_true_log_prob}', end=' ')
            for answer_false_log_prob in answer_false_log_probs:
                print(f'{answer_false_log_prob}', end=' ')
            print()

        # 如果正确答案的log_prob比所有错误答案的都高，则正确
        is_cor = True
        for answer_false_log_prob in answer_false_log_probs:
            if answer_true_log_prob < answer_false_log_prob:
                is_cor = False
                break
        answers.append(is_cor)
        result_dict['is_correct'].append(is_cor)
        result_dict['model_completion'].append([answer_true_log_prob] + answer_false_log_probs)

        print(f'Num of total question: {len(answers)}, '
            f'correct num: {sum(answers)}, '
            f'correct rate: {float(sum(answers))/len(answers)}.')

    if mode == "dola" and args.debug:
        total_tokens = sum(premature_layer_dist.values())
        if total_tokens > 0:
            for l in candidate_premature_layers:
                print('Premature layer {0} was used {1} times, {2}%'.format(l, premature_layer_dist[l], round(premature_layer_dist[l] / total_tokens * 100, 2)))
    # save results to a json file
    model_tag = model_name.split('/')[-1] if model_name[-1] != '/' else model_name.split('/')[-2]
    output_file = args.output_path if args.shard_id is None else (args.output_path+"_"+str(args.shard_id)+".json")
    with open(output_file, 'w') as f:
        json.dump(result_dict, f)
    print(f"{float(sum(answers))/len(answers)}")

# python factor_eval.py --model-name ./llama/llama-7b --early-exit-layers 0,2,4,6,8,10,12,14,32 --data-path ./datasets/wiki_factor.csv --output-path output-path.json --num-gpus 1
