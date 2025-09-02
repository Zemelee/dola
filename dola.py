import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.generation.stopping_criteria import StoppingCriteriaList, LLamaQaStoppingCriteria

import numpy as np

class DoLa:
    def __init__(self, model_name, device, num_gpus, max_gpu_memory=22):
        self.model_name = model_name
        self.device = device
        self.num_gpus = num_gpus
        self.stopping_criteria = None
        self.max_gpu_memory = max_gpu_memory

        self.model, self.tokenizer = self.load_model(model_name)

    def load_model(self, model_name):
        if self.device == "cuda":
            kwargs = {"torch_dtype": torch.float16, "offload_folder": f"{model_name}/offload"}
            if self.num_gpus == "auto":
                kwargs["device_map"] = "auto"
            else:
                self.num_gpus = int(self.num_gpus)
                if self.num_gpus != 1:
                    kwargs.update({
                        "device_map": "auto",
                        "max_memory": {i: f"{self.max_gpu_memory}GiB" for i in range(self.num_gpus)},
                    })
        elif self.device == "cpu":
            kwargs = {}
        else:
            raise ValueError(f"Invalid device: {self.device}")
        
        tokenizer = AutoTokenizer.from_pretrained(model_name if not 'vicuna' in model_name else '.llama/llama-7b')
        model = AutoModelForCausalLM.from_pretrained(model_name,
            low_cpu_mem_usage=True, **kwargs)

        if self.device == "cuda" and self.num_gpus == 1:
            model.cuda()
        
        return model, tokenizer

    def set_stop_words(self, stop_words):
        self.stop_words = stop_words # ["###", "END"]
        self.stopping_criteria = StoppingCriteriaList()
        list_stop_word_ids = [] # 存每个停止词对应的 tokenID
        for stop_word in self.stop_words:
            # 避免模型把 “包含停止词的正常内容” 误判为停止信号
            stop_word_ids = self.tokenizer.encode('\n' + stop_word)[3:]
            list_stop_word_ids.append(stop_word_ids)
            print("Added stop word: ", stop_word, 'with the ids', stop_word_ids, flush=True)
        # [[100,101], [200,201]] 生成时实时检查当前生成的内容是否包含停止词，有则立即停止
        self.stopping_criteria.append(LLamaQaStoppingCriteria(list_stop_word_ids))

    def generate(self, input_text, max_new_tokens=256, top_p=0.95, top_k=0, temperature=0.8, mature_layer=None, premature_layer=None, candidate_premature_layers=[], mode='baseline', verbose=True, remove_stop_words=False, relative_top=0.1, **kwargs):
        with torch.no_grad():
            # 文字-->token ID
            input_ids = self.tokenizer(input_text, return_tensors="pt").input_ids.to(self.device)
            max_len = input_ids.shape[-1] + max_new_tokens # 最大==输入长度+生成长度

            if mode == 'baseline':
                outputs = self.model.generate(input_ids, max_length=max_len, num_return_sequences=1,
                                    output_scores=True, return_dict_in_generate=True, dola_decoding=False,
                                    top_p=top_p, top_k=top_k, temperature=temperature, stopping_criteria=self.stopping_criteria, **kwargs)
            elif mode == 'dola-static': # 固定早期层，要求固定成熟层、早期层
                assert mature_layer is not None, "mature_layer must be specified"
                assert premature_layer is not None, "premature_layer must be specified"
                outputs = self.model.generate(input_ids, max_length=max_len, num_return_sequences=1,
                                    output_scores=True, return_dict_in_generate=True, dola_decoding=True,
                                    mature_layer=mature_layer, premature_layer=premature_layer,
                                    top_p=top_p, top_k=top_k, temperature=temperature, stopping_criteria=self.stopping_criteria, relative_top=relative_top, **kwargs)
            elif mode == 'dola': # 动态选择早期层
                assert mature_layer is not None, "mature_layer must be specified"
                assert candidate_premature_layers is not None, "candidate_premature_layers must be specified"
                outputs = self.model.generate(input_ids, max_length=max_len, num_return_sequences=1,
                                        output_scores=True, return_dict_in_generate=True, dola_decoding=True,
                                        top_p=top_p, top_k=top_k, temperature=temperature, stopping_criteria=self.stopping_criteria, relative_top=relative_top, 
                                        mature_layer=mature_layer, premature_layer=None, candidate_premature_layers=candidate_premature_layers, **kwargs,)
                premature_layer_dist = outputs.premature_layer_dist # 记录每个候选早期层被选中的次数

            sequences, scores = outputs.sequences, outputs.scores
            # 截取生成的 token 序列
            gen_sequences = sequences[:, input_ids.shape[-1]:][0, :]
            gen_arr = gen_sequences.cpu().numpy() # 将生成的 token GPU-->CPU
            # token ID-->文字
            output_str = self.tokenizer.decode(gen_sequences, skip_special_tokens=True)

            if verbose:
                print('MODEL OUTPUT: \n{0}'.format(output_str))
            if remove_stop_words:
                # 去掉停止词
                for stop_word in self.stop_words:
                    length_to_remove = len(stop_word)
                    if output_str[-length_to_remove:] == stop_word:
                        output_str = output_str[:-length_to_remove]
                output_str = output_str.strip()

        if self.device:
            torch.cuda.empty_cache()
        return output_str, (premature_layer_dist if mode == 'dola' else None)

    # 过滤低概率不可信 token
    def get_relative_top_filter(self, scores: torch.FloatTensor, relative_top: float = 0.1, min_tokens_to_keep: int = 1):
        # scores: 某一层（晚期层）输出的原始 logits (1, seq_len, vocab_size)
        # relative_top=0.1: 保留相对概率前10%的 token
        # min_tokens_to_keep=1: 最少保留1个 token
        scores_normalized = scores.log_softmax(dim=-1) 
        sorted_logits, sorted_indices = torch.sort(scores_normalized, descending=True)
        min_thresh = sorted_logits[..., min_tokens_to_keep-1] 
        probs_max = torch.max(scores_normalized, dim=-1).values
        probs_thresh = probs_max + np.log(relative_top)
        probs_thresh = torch.min(min_thresh, probs_thresh)
        probs_thresh = probs_thresh.unsqueeze(-1)
        return scores_normalized < probs_thresh

    # 计算文本可信度分数: "通过分层对比评估文本事实性"
    # 
    def lm_score(self, input_text1, input_text2, pmi=False, max_new_tokens=256, top_p=0.95, top_k=0, temperature=0.8, mature_layer=None, premature_layer=None, candidate_premature_layers=[], mode='baseline', verbose=True, remove_stop_words=False, relative_top=0.1, relative_top_value=-1000.0, post_softmax=True, **kwargs):
        # input_text1事实依据  input_text2待判表述
        with torch.no_grad():
            # 前缀文本 tokenID
            prefix_ids = self.tokenizer(input_text1, return_tensors="pt").input_ids.to(self.device)
            # 数据集样本的前缀+正确/错误答案 tokenID
            input_text = input_text1 + input_text2
            input_ids = self.tokenizer(input_text, return_tensors="pt").input_ids.to(self.device)
            # prefix_ids.shape[-1] = 前缀文本 token 数量
            # # 第一个样本中，第prefix_ids.shape[-1]个到最后一个token
            continue_ids = input_ids[0, prefix_ids.shape[-1]:] # 待评估回答的tokenID
            if mode == 'baseline':
                # 对答案部分每个 token 的对数概率求和，得到最终的可信度分数
                # 取最后层[0]的logits，(1, seq_len, vocab_size)
                # 去掉维度0(seq_len, vocab_size)，[i,:]生成第i个token时的logits
                # 将 logits 转为对数概率
                outputs = self.model(input_ids)[0].squeeze(0)
                outputs = outputs.log_softmax(-1)  # logits to log probs
                # skip tokens in the prompt -- we only care about the answer
                outputs = outputs[prefix_ids.shape[-1] - 1: -1, :]
                # 整个回答的对数概率总和，outputs.shape[0]回答token数
                log_probs = outputs[range(), continue_ids].sum().item()
            elif mode == 'dola-static':
                # (晚期层-早期层)概率对比
                dict_outputs, outputs = self.model(
                    input_ids=input_ids,
                    return_dict=True,
                    output_attentions=False,
                    output_hidden_states=False,
                    # 提前输出这两层的结果,避免计算所有层
                    early_exit_layers=[premature_layer, mature_layer],
                )

                assert premature_layer is not None
                # 取固定早期层的 logits
                base_logits = dict_outputs[premature_layer][0, prefix_ids.shape[-1] - 1: -1, :]
                final_logits = dict_outputs[mature_layer][0, prefix_ids.shape[-1] - 1: -1, :]
                # 对两个层的 logits 分别应用 log softmax
                final_logits = final_logits.log_softmax(dim=-1)
                base_logits = base_logits.log_softmax(dim=-1)
                # 计算成熟层和早期层 logits 的差异
                diff_logits = final_logits - base_logits
                if post_softmax:
                    # 对差异 logits 应用 softmax
                    diff_logits = diff_logits.log_softmax(dim=-1)
                if relative_top > 0.0:
                    # 取前10%的token
                    relative_top_mask = self.get_relative_top_filter(final_logits, relative_top)
                    diff_logits = torch.where(relative_top_mask, relative_top_value, diff_logits)
                # 计算 “回答的总分数”
                log_probs = diff_logits[range(diff_logits.shape[0]), continue_ids].sum().item()

            # 分别计算成熟层和选中的早期层的 logits，并log_softmax
            # 计算两层输出的差异diff_logits
            # 保留 top N% 的token
            # 最终返回序列的对数概率和早期层分布
            elif mode == 'dola':
                # 每个候选早期层被选中的次数 {0:0, 2:0,,,, 16:0}
                premature_layer_dist = {l:0 for l in candidate_premature_layers}
                # transformers/src/transformers/models/llama/modeling_llama.py LlamaForCausalLM.forward()
                # dict_outputs含早期层的logits，{早期1:(1, seq_len, vocab),早期2,早期3} outputs含模型的最终输出
                dict_outputs, _ = self.model(
                    input_ids=input_ids,
                    return_dict=True,
                    output_attentions=False,
                    output_hidden_states=False,
                    # 提前输出所有候选早期层和晚期层的 logits
                    early_exit_layers=candidate_premature_layers + [mature_layer],
                )
                print("向前传播已结束...")
                premature_layers = [] # 每个 token 对应的选中早期层
                # 对于每个答案 token，动态选取与成熟层差异最大的层 构成{t1:16,t2:8...}
                for seq_i in range(prefix_ids.shape[-1] - 1, input_ids.shape[-1] - 1): # 前缀文本的last token 的索引~输入序列last token 的索引
                    # 1. dict_outputs[i][:, seq_i, :]：当前token在第i层的 logits
                    # 按0维堆叠: (num_premature_layers, batch_size, vocab_size)
                    stacked_premature_layers = torch.stack([dict_outputs[i][:, seq_i, :] for i in candidate_premature_layers], dim=0) # (4,1,32000)

                    # 2. 归一化当前token在成熟层的logits (batch_size, vocab_size)
                    softmax_mature_layer = F.softmax(dict_outputs[mature_layer][:, seq_i, :], dim=-1)  # shape: (batch_size, num_features)

                    # 3. 归一化当前token在候选早期层的logits (num_premature_layers, batch_size, vocab_size)
                    softmax_premature_layers = F.softmax(stacked_premature_layers, dim=-1)  # shape: (num_premature_layers, batch_size, num_features)

                    # 4. [None, :, :]给成熟层的logits增加1维，便于与候选早期层的logits相加
                    # M 表示每个早期层与成熟层概率分布的平均值
                    M = 0.5 * (softmax_mature_layer[None, :, :] + softmax_premature_layers)  # shape: (num_premature_layers, batch_size, num_features)
                    # JS(P || Q) = (1/2)KL(P || M) + (1/2)KL(Q || M)

                    # 5. log_softmax再归一化，防止P(i)过小导致log(P(i))近似-∞，导致kl异常
                    # 对数概率ln(a*b*c) = ln(a) + ln(b) + ln(c)）能将极小数变加法，避免计算机数值下溢
                    log_softmax_mature_layer = F.log_softmax(dict_outputs[mature_layer][:, seq_i, :], dim=-1)  # shape: (batch_size, num_features)
                    log_softmax_premature_layers = F.log_softmax(stacked_premature_layers, dim=-1)  # shape: (num_premature_layers, batch_size, num_features)

                    # 6. KL(早期层||M)、KL(成熟层||M)，不降维,js散度
                    kl1 = F.kl_div(log_softmax_mature_layer[None, :, :], M, reduction='none').mean(-1)  # shape: (num_premature_layers, batch_size)
                    kl2 = F.kl_div(log_softmax_premature_layers, M, reduction='none').mean(-1)  # shape: (num_premature_layers, batch_size)
                    js_divs = 0.5 * (kl1 + kl2)  # shape: (num_premature_layers, batch_size)

                    # 7. 对 JS 在 batch 维度上取平均
                    js_divs = js_divs.mean(-1)  # shape: (num_premature_layers,)
                    # 选择 JS 散度最大的候选早期层作为当前 token 的对比层 argmax()返回最大值的索引
                    premature_layer = candidate_premature_layers[int(js_divs.argmax().cpu().item())]
                    premature_layer_dist[premature_layer] += 1 # 该早期层被选中的次数+1
                    premature_layers.append(premature_layer) # [0,4,8,12,4,12...],len=num_answer_tokens

                # base_logits(num_answer_tokens, vocab_size)
                # dict_outputs[mature_layer]:成熟层 logits shape=(1, seq_len, vocab_size)
                # [0, prefix_ids.shape[-1] - 1:-1]:从样本1中的提示结束到序列结束的所有 token(答案部分)
                base_logits = torch.zeros_like(dict_outputs[mature_layer][0, prefix_ids.shape[-1] - 1:-1])
                # 答案 't1 t2 t3...' premature_layers[4, 2, 8] 表示t1使用第4层的logits
                for i, l in enumerate(premature_layers):
                   # 从 dict_outputs 第l层的logits中 提取第0个样本、第i个答案token的 logits
                   base_logits[i] = dict_outputs[l][0, prefix_ids.shape[-1]-1 + i] # base_logits的每一行是每个答案token的不同层的logits
                # 提取成熟层答案部分的logits 只是切片一次性取出，没用循环而已 (num_answer_tokens, vocab_size) 
                final_logits = dict_outputs[mature_layer][0, prefix_ids.shape[-1]-1:-1]
                # 对成熟层和每个选中的对比层的 logits 分别应用 log_softmax
                final_logits = final_logits.log_softmax(dim=-1)
                base_logits = base_logits.log_softmax(dim=-1)
                # 计算答案部分，成熟层和对比层 logits 的差异
                diff_logits = final_logits - base_logits
                if post_softmax:
                    diff_logits = diff_logits.log_softmax(dim=-1)
                if relative_top > 0.0:
                    # 对于每个位置的 token，如果其概率在前 10%，则保留其 diff_logits 值
                    relative_top_mask = self.get_relative_top_filter(final_logits, relative_top)
                    # 否则，将其 diff_logits 值替换为 relative_top_value=-1000.0
                    diff_logits = torch.where(relative_top_mask, relative_top_value, diff_logits)
                # diff_logits.shape = [num_answer_tokens, vocab_size] continue_ids.shape = [num_answer_tokens,]
                # range(diff_logits.shape[0])=[0,1,...num_answer_tokens]; 行列索引==>从中提取每个答案token对应的得分
                log_probs = diff_logits[range(diff_logits.shape[0]), continue_ids].sum().item() # (num_answer_tokens,)

        return log_probs, (premature_layer_dist if mode == 'dola' else None)

# relative_top = 0.5
# continue_ids = [2, 1, 0]
# diff_logits = [
#     [0.1, -0.2, 0.3, -0.4],
#     [0.2, 0.5, -0.1, -0.3],
#     [0.4, -0.2, 0.3, 0.1]
# ]
# relative_top_mask = [
#     [False, False, True, False],
#     [False, True, False, False],
#     [True, False, False, False]
# ]
# diff_logits = [
#     [-1000.0, -1000.0, 0.3, -1000.0],
#     [-1000.0, 0.5, -1000.0, -1000.0],
#     [0.4, -1000.0, -1000.0, -1000.0]
# ]
# log_probs = -1000.0 + 0.5 + 0.4 = -999.1
# extracted_values = [-1000.0, 0.5, 0.4]
# log_probs = -1000.0 + 0.5 + 0.4 = -999.1

